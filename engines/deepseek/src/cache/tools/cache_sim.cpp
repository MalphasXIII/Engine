#include "eng/cache/trace.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

using namespace eng::cache;
namespace {
constexpr double gib = 1073741824.0, mib = 1048576.0;
double number(const std::string& value) {
    std::size_t end = 0;
    const auto x = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(x) || x < 0) throw std::invalid_argument("invalid numeric argument");
    return x;
}
std::uint64_t bytes(const std::string& value, double unit) {
    const auto result = number(value) * unit;
    if (result >= static_cast<double>(std::numeric_limits<std::uint64_t>::max()))
        throw std::invalid_argument("byte argument out of range");
    return static_cast<std::uint64_t>(result);
}
Trace synthetic(std::uint64_t seed) {
    Trace trace{40, 384, 6, {}};
    std::mt19937_64 random(seed);
    for (std::uint32_t pass = 0; pass < 256; ++pass) {
        for (std::uint16_t layer = 0; layer < trace.layers; ++layer) {
            TraceRecord record{pass, layer, 1, {}};
            while (record.selections.size() < trace.k) {
                const auto u = static_cast<double>(random() >> 11) * 0x1p-53;
                const auto rank = static_cast<unsigned>(std::exp(u * std::log(384.0))) - 1;
                const auto expert = static_cast<std::uint16_t>((rank * 73 + layer * 29 + pass / 8) % 384);
                if (std::none_of(record.selections.begin(), record.selections.end(), [expert](auto s) { return s.expert == expert; }))
                    record.selections.push_back({expert, 0, static_cast<float>(1.0 / (1 + rank))});
            }
            trace.records.push_back(std::move(record));
        }
    }
    return trace;
}
std::uint64_t belady(const Trace& trace, const Config& cfg) {
    std::vector<std::uint32_t> stream;
    for (const auto& record : trace.records)
        for (const auto& selection : record.selections)
            stream.push_back(static_cast<std::uint32_t>(record.layer) * cfg.experts + selection.expert);
    std::vector<std::size_t> next(stream.size());
    std::unordered_map<std::uint32_t, std::size_t> seen;
    for (std::size_t i = stream.size(); i-- > 0;) {
        const auto it = seen.find(stream[i]);
        next[i] = it == seen.end() ? stream.size() : it->second;
        seen[stream[i]] = i;
    }
    const auto min_bytes = *std::min_element(cfg.expert_bytes.begin(), cfg.expert_bytes.end());
    const auto cap = cfg.ram_bytes / min_bytes + cfg.vram_bytes / min_bytes + (cfg.ram_bytes % min_bytes + cfg.vram_bytes % min_bytes) / min_bytes;
    std::unordered_map<std::uint32_t, std::size_t> cache;
    std::uint64_t misses = 0;
    for (std::size_t i = 0; i < stream.size(); ++i) {
        if (auto hit = cache.find(stream[i]); hit != cache.end()) { hit->second = next[i]; continue; }
        ++misses;
        if (!cap) continue;
        if (cache.size() == cap) {
            const auto victim = std::max_element(cache.begin(), cache.end(), [](auto a, auto b) { return a.second < b.second; });
            cache.erase(victim);
        }
        cache[stream[i]] = next[i];
    }
    return misses;
}
}
int main(int argc, char** argv) try {
    std::string trace_path, sizes, policy = "all";
    std::uint64_t seed = 0, background = 0;
    bool use_synthetic = false, csv = false;
    double ssd = 2484;
    Config cfg;
    cfg.vram_bytes = static_cast<std::uint64_t>(8 * gib);
    cfg.ram_bytes = static_cast<std::uint64_t>(44 * gib);
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--csv") { csv = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[i];
        if (key == "--trace") trace_path = value;
        else if (key == "--synthetic") { seed = std::stoull(value); use_synthetic = true; }
        else if (key == "--ram-gib") cfg.ram_bytes = bytes(value, gib);
        else if (key == "--vram-gib") cfg.vram_bytes = bytes(value, gib);
        else if (key == "--background-mib") background = bytes(value, mib);
        else if (key == "--ssd-mb-s") ssd = number(value);
        else if (key == "--max-skipped") cfg.max_skipped_weight = static_cast<float>(number(value));
        else if (key == "--expert-bytes") sizes = value;
        else if (key == "--policy") policy = value;
        else if (key == "--mode" && (value == "exact" || value == "approx"))
            cfg.mode = value == "exact" ? Mode::Exact : Mode::Approximate;
        else throw std::invalid_argument("invalid option " + key);
    }
    if (use_synthetic == !trace_path.empty() || ssd <= 0) throw std::invalid_argument("select one trace source and a positive SSD rate");
    const auto trace = use_synthetic ? synthetic(seed) : read_trace(trace_path);
    cfg.layers = static_cast<std::uint16_t>(trace.layers);
    cfg.experts = static_cast<std::uint16_t>(trace.experts);
    if (sizes.empty()) cfg.expert_bytes.assign(cfg.layers, 6 * 1048576);
    else {
        std::ifstream file(sizes);
        if (!file) throw std::runtime_error("cannot open expert sizes");
        std::string value;
        while (std::getline(file, value)) {
            const auto size = bytes(value, 1);
            if (size > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("expert size too large");
            cfg.expert_bytes.push_back(static_cast<std::uint32_t>(size));
        }
    }
    if (cfg.expert_bytes.size() != cfg.layers ||
        std::any_of(cfg.expert_bytes.begin(), cfg.expert_bytes.end(), [](auto n) { return n == 0; }))
        throw std::invalid_argument("invalid expert sizes");
    const auto bound = belady(trace, cfg);
    const char* source = use_synthetic ? "synthetic" : "trace";
    const std::pair<const char*, Policy> policies[] = {{"lru", Policy::Lru}, {"lfu", Policy::Lfu},
        {"adaptive", Policy::Adaptive}, {"predictive", Policy::Predictive}};
    if (!csv) std::cout << "Source " << source << "\nBelady relaxed lower bound, pair misses " << bound << '\n';
    else std::cout << "source,policy,vram_share,ram_share,disk_share,skipped_share,skipped_weight_share,demand_gib,prefetch_gib,disk_ms_per_pass,belady_pair_misses\n";
    bool ran = false;
    for (const auto [name, selected] : policies) {
        if (policy != "all" && policy != name) continue;
        ran = true;
        cfg.policy = selected;
        Cache cache(cfg);
        std::vector<Transfer> idle;
        cache.warm_up(idle);
        for (const auto& t : idle) cache.finish_transfer(t.id, true);
        Plan plan;
        std::unordered_set<std::uint32_t> passes;
        for (const auto& record : trace.records) {
            cache.begin(record.layer, record.selections, plan);
            for (const auto& t : plan.transfers) cache.finish_transfer(t.id, true);
            cache.end(plan.ticket);
            if (background) {
                cache.background(static_cast<std::uint16_t>((record.layer + 1) % cfg.layers), background, idle);
                for (const auto& t : idle) cache.finish_transfer(t.id, true);
            }
            passes.insert(record.pass);
        }
        const auto s = cache.stats();
        const auto count = static_cast<double>(std::max<std::uint64_t>(s.selections, 1));
        const auto latency = static_cast<double>(s.demand_bytes) / (ssd * 1000 * static_cast<double>(std::max<std::size_t>(passes.size(), 1)));
        if (csv) {
            std::cout << source << ',' << name << ',' << s.vram_hits / count << ',' << s.ram_hits / count << ','
                << s.misses / count << ',' << s.skipped / count << ',' << (s.selected_weight ? s.skipped_weight / s.selected_weight : 0)
                << ',' << s.demand_bytes / gib << ',' << s.prefetch_bytes / gib << ',' << latency << ',' << bound << '\n';
        } else {
            std::cout << name << " VRAM " << s.vram_hits / count << " RAM " << s.ram_hits / count
                << " disk " << s.misses / count << " skipped " << s.skipped / count
                << " skipped weight " << (s.selected_weight ? s.skipped_weight / s.selected_weight : 0)
                << " demand GiB " << s.demand_bytes / gib << " prefetch GiB " << s.prefetch_bytes / gib
                << " estimated disk ms/pass " << latency << '\n';
        }
    }
    if (!ran) throw std::invalid_argument("unknown policy");
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
