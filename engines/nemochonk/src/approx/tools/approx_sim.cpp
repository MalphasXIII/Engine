// Replays routing choices through the cache and compares the settings of the fast mode: how much weight is
// skipped or replaced, how many reads are avoided. It says nothing about text quality or engine speed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "eng/approx/chooser.h"
#include "eng/cache/trace.h"

using namespace eng;

namespace {
struct Record {
    std::uint32_t pass;
    std::uint16_t layer, positions;
    std::vector<gops::RouteEntry> top;            // synthetic only
    std::vector<cache::Selection> chosen;         // from a trace
};
std::vector<float> list(const char* text) {
    std::vector<float> v;
    for (const char* p = text; *p;) {
        char* end;
        v.push_back(std::strtof(p, &end));
        if (end == p || !(v.back() >= 0)) throw std::invalid_argument("bad list of numbers");
        p = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') throw std::invalid_argument("bad list of numbers");
    }
    return v;
}
std::vector<Record> synthetic(std::uint64_t seed) {
    std::vector<Record> out;
    std::mt19937_64 r(seed);
    std::normal_distribution<float> g;
    std::vector<std::vector<float>> usual(40, std::vector<float>(384));
    for (auto& l : usual) for (float& v : l) v = g(r);
    std::vector<gops::RouteEntry> e(384);
    for (std::uint32_t pass = 0; pass < 300; ++pass)
        for (std::uint16_t l = 0; l < 40; ++l) {
            Record x{pass, l, 1, {}, {}};
            for (std::uint32_t i = 0; i < 384; ++i) {
                const float s = std::sqrt(std::log1p(std::exp(1.5f * usual[l][i] + g(r))));
                e[i] = {i, s, s};
            }
            std::partial_sort(e.begin(), e.begin() + gops::kRouteTop, e.end(), [](auto& a, auto& b) { return a.biased > b.biased; });
            x.top.assign(e.begin(), e.begin() + gops::kRouteTop);
            out.push_back(std::move(x));
        }
    return out;
}
}  // namespace

int main(int argc, char** argv) try {
    std::string trace;
    std::vector<float> gaps{0}, skips{0, .1f, .2f, .35f};
    double vram = 6, ram = 40;
    bool renormalise = false, made_up = false;
    std::uint64_t seed = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { if (++i == argc) throw std::invalid_argument("missing value for " + a); return argv[i]; };
        if (a == "--vram-gib") vram = std::stod(next());
        else if (a == "--ram-gib") ram = std::stod(next());
        else if (a == "--gap") gaps = list(next());
        else if (a == "--max-skipped") skips = list(next());
        else if (a == "--renormalise") renormalise = true;
        else if (a == "--synthetic") made_up = true, seed = std::stoull(next());
        else if (a[0] != '-' && trace.empty()) trace = a;
        else throw std::invalid_argument("unknown option " + a);
    }
    if (made_up == !trace.empty()) throw std::invalid_argument("usage: approx_sim <trace.ert1> | --synthetic <seed> [--vram-gib x] [--ram-gib x] [--gap a,b] [--max-skipped a,b] [--renormalise]");
    cache::Config cfg;
    std::vector<Record> records;
    if (made_up) {
        records = synthetic(seed);
        std::puts("SYNTHETIC choices drawn at random: only useful to compare settings with each other.");
    } else {
        auto t = cache::read_trace(trace);
        cfg.layers = static_cast<std::uint16_t>(t.layers), cfg.experts = static_cast<std::uint16_t>(t.experts);
        for (auto& r : t.records) records.push_back({r.pass, r.layer, r.positions, {}, std::move(r.selections)});
        if (gaps != std::vector<float>{0}) std::puts("This trace holds the chosen experts only, not the 16 candidates: replacement cannot be simulated, --gap is ignored.");
        gaps = {0};
    }
    cfg.expert_bytes.assign(cfg.layers, 6300000);
    cfg.vram_bytes = static_cast<std::uint64_t>(vram * 1073741824.0), cfg.ram_bytes = static_cast<std::uint64_t>(ram * 1073741824.0);
    double base = -1;
    std::printf("%6s %12s %15s %16s %14s %14s\n", "gap", "max skipped", "weight skipped", "weight replaced", "MiB per pass", "reads avoided");
    std::vector<float> settings = skips;
    settings.insert(settings.begin(), -1);         // exact mode first, the reference
    for (const float gap : gaps)
        for (const float skip : settings) {
            const bool exact = skip < 0;
            if (exact && gap != gaps[0]) continue;
            cfg.mode = exact ? cache::Mode::Exact : cache::Mode::Approximate;
            cfg.max_skipped_weight = std::max(skip, 0.0f);
            cache::Cache c(cfg);
            approx::Config ac;
            ac.max_score_gap = gap, ac.renormalise = renormalise;
            approx::Chooser chooser(ac);
            std::vector<cache::Transfer> idle;
            c.warm_up(idle);
            for (const auto& t : idle) c.finish_transfer(t.id, true);
            cache::Plan plan;
            std::vector<cache::Tier> tiers(cfg.experts);
            std::vector<cache::Selection> chosen;
            std::vector<mem::Skipped> skipped;
            std::uint64_t positions = 0;
            float factor[8];
            for (const Record& r : records) {
                if (made_up) {
                    for (std::uint16_t e = 0; e < cfg.experts; ++e) {
                        const auto slot = c.where({r.layer, e});
                        tiers[e] = slot ? slot->tier : cache::Tier::Disk;
                    }
                    chooser.choose(!exact, r.top, r.positions, tiers, chosen);
                } else {
                    chosen = r.chosen;
                }
                c.begin(r.layer, chosen, plan);
                for (const auto& t : plan.transfers) c.finish_transfer(t.id, true);
                skipped.clear();
                for (const auto& i : plan.items) if (i.skip_mask) skipped.push_back({i.expert, i.skip_mask});
                chooser.settle(chosen, skipped, factor);
                c.end(plan.ticket);
                positions += r.positions;
            }
            const double passes = records.empty() ? 1 : records.back().pass + 1.0;
            const double mib = static_cast<double>(c.stats().demand_bytes) / 1048576.0 / passes;
            if (exact) base = mib;
            const auto s = chooser.stats();
            const double n = static_cast<double>(std::max<std::uint64_t>(positions, 1));
            std::printf("%6.2f %12s %14.2f%% %15.2f%% %14.1f %13.1f%%\n", gap, exact ? "exact" : std::to_string(skip).substr(0, 4).c_str(), 100 * s.skipped_weight / n,
                        100 * s.replaced_weight / n, mib, base > 0 ? 100 * (1 - mib / base) : 0.0);
        }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "approx_sim: %s\n", e.what());
    return 1;
}
