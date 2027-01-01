// Random operations checked against an independent model of the residency rules, then timings.
#include "eng/cache/cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

using namespace eng::cache;

static unsigned long long op = 0;
#define CHECK(x) \
    do { \
        if (!(x)) { \
            std::printf("FAILED line %d: %s (operation %llu)\n", __LINE__, #x, op); \
            std::exit(1); \
        } \
    } while (0)

using Key = std::tuple<int, int, unsigned>;  // tier, class, index
static Key key(const Slot& s) { return {static_cast<int>(s.tier), s.size_class, s.index}; }

struct Sim {
    struct Cell {
        int expert = -1;
        bool ready = false;
        int pins = 0;
        std::uint64_t transfer = 0;
        int source = 0;
    };
    struct Open {
        std::uint64_t id;
        std::vector<Slot> slots;
        std::vector<std::uint64_t> waits;
    };

    Config cfg;
    Cache c;
    std::map<Key, Cell> cells;
    std::map<std::uint64_t, Transfer> flying;
    std::vector<Open> open;
    std::mt19937_64 r;
    std::uint64_t demand = 0, other = 0, failed = 0, pairs = 0, skipped = 0;

    Sim(const Config& f, std::uint64_t seed) : cfg(f), c(f), r(seed) {}
    int id(ExpertId e) const { return e.layer * cfg.experts + e.expert; }
    double unit() { return static_cast<double>(r() >> 11) * 0x1p-53; }

    void started(const Transfer& t) {
        CHECK(t.id && !flying.count(t.id));
        CHECK(t.destination.index < c.slot_count(t.destination.tier, t.destination.size_class));
        CHECK(t.destination.size_class == c.size_class(t.expert.layer) && t.bytes == cfg.expert_bytes[t.expert.layer]);
        // Never overwrite something in use, never load an expert twice into one tier.
        auto& d = cells[key(t.destination)];
        CHECK(!d.pins && !d.transfer && !d.source);
        for (auto& [k, x] : cells)
            if (&x != &d && x.expert == id(t.expert) && std::get<0>(k) == static_cast<int>(t.destination.tier)) CHECK(x.pins && !x.ready);
        d = {id(t.expert), false, 0, t.id, 0};
        CHECK((t.from == Tier::Ram) == t.source.has_value());
        if (t.source) {
            auto& s = cells[key(*t.source)];
            CHECK(s.expert == id(t.expert) && s.ready && t.destination.tier == Tier::Vram);
            ++s.source;
        }
        flying[t.id] = t;
    }

    // The RAM copy is dropped as soon as the VRAM copy is ready and nobody uses the RAM one.
    void drop_duplicates() {
        std::set<int> in_vram;
        for (auto& [k, x] : cells)
            if (std::get<0>(k) == static_cast<int>(Tier::Vram) && x.ready) in_vram.insert(x.expert);
        for (auto& [k, x] : cells)
            if (std::get<0>(k) == static_cast<int>(Tier::Ram) && x.ready && !x.pins && !x.source && in_vram.count(x.expert)) x = {};
    }

    void begin(int layer) {
        std::vector<Selection> sel;
        const int positions = 1 + static_cast<int>(r() % 8), k = 1 + static_cast<int>(r() % 6);
        for (int p = 0; p < positions; ++p) {
            std::set<int> used;
            while (static_cast<int>(used.size()) < k) {
                const int e = static_cast<int>(std::pow(unit(), 2.5) * cfg.experts);
                if (used.insert(e).second)
                    sel.push_back({static_cast<std::uint16_t>(e), static_cast<std::uint8_t>(p), r() % 9 ? static_cast<float>(r() % 1000) / 999 : 0.f});
            }
        }
        std::map<int, std::optional<Slot>> before;
        for (auto& s : sel) before[s.expert] = c.where({static_cast<std::uint16_t>(layer), s.expert});
        Plan plan;
        c.begin(static_cast<std::uint16_t>(layer), sel, plan);
        Open o{plan.ticket, {}, {}};
        for (auto& t : plan.transfers) {
            CHECK(t.from == Tier::Disk && t.destination.tier == Tier::Ram);
            started(t);
            demand += t.bytes;
        }
        std::map<int, Item> items;
        int order = 0;
        for (auto& it : plan.items) {
            CHECK(items.emplace(it.expert, it).second);
            CHECK(static_cast<int>(it.action) >= order);
            order = static_cast<int>(it.action);
        }
        double total[8]{}, skip[8]{};
        int left[8]{}, gone[8]{};
        std::map<int, int> want;
        for (auto& s : sel) {
            auto& it = items.at(s.expert);
            const int bit = 1 << s.position;
            want[s.expert] |= bit;
            total[s.position] += s.weight;
            CHECK(((it.compute_mask & bit) != 0) != ((it.skip_mask & bit) != 0));
            if (it.skip_mask & bit) {
                skip[s.position] += s.weight;
                ++gone[s.position];
                ++skipped;
            } else {
                ++left[s.position];
            }
            ++pairs;
        }
        CHECK(want.size() == items.size());
        for (auto& [e, m] : want) CHECK((items[e].compute_mask | items[e].skip_mask) == m);
        for (int p = 0; p < positions; ++p)
            if (gone[p]) {
                CHECK(cfg.mode == Mode::Approximate);
                CHECK(left[p] >= cfg.min_experts_per_position);
                CHECK(skip[p] <= total[p] * cfg.max_skipped_weight + 1e-6);
            }
        for (auto& [e, it] : items) {
            if (it.action == Action::Skip) {
                CHECK(!it.compute_mask && !before[e]);
                continue;
            }
            CHECK(it.compute_mask && !it.skip_mask);
            auto& x = cells[key(it.slot)];
            CHECK(x.expert == layer * cfg.experts + e);
            if (it.action == Action::LoadCpu) {
                CHECK(it.transfer && it.transfer == x.transfer && flying.count(it.transfer));
                CHECK(!before[e]);
                o.waits.push_back(it.transfer);
            } else {
                CHECK(x.ready && before[e] && *before[e] == it.slot);
                CHECK((it.action == Action::Gpu) == (it.slot.tier == Tier::Vram));
            }
            ++x.pins;
            o.slots.push_back(it.slot);
        }
        open.push_back(o);
    }

    void finish(std::uint64_t t, bool ok) {
        const auto x = flying.at(t);
        flying.erase(t);
        c.finish_transfer(t, ok);
        auto& d = cells[key(x.destination)];
        d.transfer = 0;
        d.ready = ok;
        if (!ok) {
            ++failed;
            if (!d.pins) d.expert = -1;
        }
        if (x.source) --cells[key(*x.source)].source;
        bool refused = false;
        try { c.finish_transfer(t, ok); } catch (const std::invalid_argument&) { refused = true; }
        CHECK(refused);
        drop_duplicates();
    }

    void end(std::size_t i) {
        const auto o = open[i];
        for (auto w : o.waits)
            if (flying.count(w)) finish(w, r() % 50 != 0);
        c.end(o.id);
        open.erase(open.begin() + static_cast<std::ptrdiff_t>(i));
        for (auto& s : o.slots) {
            auto& x = cells[key(s)];
            if (!--x.pins && !x.ready && !x.transfer) x.expert = -1;
        }
        drop_duplicates();
    }

    void consistent() {
        for (int l = 0; l < cfg.layers; ++l)
            for (int e = 0; e < cfg.experts; ++e)
                if (auto w = c.where({static_cast<std::uint16_t>(l), static_cast<std::uint16_t>(e)})) {
                    auto& x = cells[key(*w)];
                    CHECK(x.expert == l * cfg.experts + e && x.ready);
                }
    }

    void run(int n) {
        std::vector<Transfer> out;
        if (r() % 2) {
            c.warm_up(out);
            for (auto& t : out) { started(t); other += t.bytes; }
        }
        for (int i = 0; i < n; ++i) {
            ++op;
            const auto a = r() % 10;
            if (a < 3 && open.size() < cfg.max_open_tickets) {
                begin(static_cast<int>(r() % cfg.layers));
            } else if (a < 5 && !open.empty()) {
                end(r() % open.size());
            } else if (a < 8 && !flying.empty()) {
                finish(flying.lower_bound(r() % (flying.rbegin()->first + 1))->first, r() % 30 != 0);
            } else {
                const std::uint64_t budget = r() % 60;
                std::uint64_t sum = 0;
                c.background(static_cast<std::uint16_t>(r() % cfg.layers), budget, out);
                for (auto& t : out) { started(t); sum += t.bytes; }
                CHECK(sum <= budget);
                other += sum;
            }
            if (i % 500 == 0) consistent();
        }
        const auto s = c.stats();
        CHECK(s.selections == pairs && s.skipped == skipped && s.demand_bytes == demand);
        CHECK(s.prefetch_bytes + s.promoted_bytes == other && s.failed_transfers == failed);
        CHECK(s.vram_hits + s.ram_hits + s.misses + s.skipped == s.selections);
        const auto usage = c.save_usage();
        Cache d(cfg);
        CHECK(d.load_usage(usage) && d.save_usage() == usage);
        auto bad = usage;
        bad[r() % bad.size()] ^= 1;
        CHECK(!d.load_usage(bad));
        bad = usage;
        bad.pop_back();
        CHECK(!d.load_usage(bad) && !d.load_usage({}));
    }
};

static void bench(Policy policy) {
    Config c;
    c.expert_bytes.assign(40, 5u << 20);
    for (std::size_t l = 0; l < 40; l += 3) c.expert_bytes[l] = 9u << 20;
    c.vram_bytes = 8ull << 30;
    c.ram_bytes = 44ull << 30;
    c.policy = policy;
    Cache k(c);
    std::vector<Transfer> out;
    k.warm_up(out);
    for (auto& t : out) k.finish_transfer(t.id, true);
    std::mt19937_64 r(5);
    std::vector<double> begins, backgrounds;
    std::vector<Selection> s;
    Plan plan;
    using Clock = std::chrono::steady_clock;
    const auto us = [](auto d) { return std::chrono::duration<double, std::micro>(d).count(); };
    for (int pass = 0; pass < 600; ++pass)
        for (int l = 0; l < 40; ++l) {
            s.clear();
            for (int p = 0; p < 8; ++p) {
                std::set<int> used;
                while (used.size() < 6) {
                    int e = static_cast<int>(std::pow(static_cast<double>(r() >> 11) * 0x1p-53, 2.0) * 384);
                    e = (e * 77 + l * 13) % 384;
                    if (used.insert(e).second) s.push_back({static_cast<std::uint16_t>(e), static_cast<std::uint8_t>(p), .5f});
                }
            }
            const auto a = Clock::now();
            k.begin(static_cast<std::uint16_t>(l), s, plan);
            const auto b = Clock::now();
            for (auto& t : plan.transfers) k.finish_transfer(t.id, true);
            k.end(plan.ticket);
            const auto g = Clock::now();
            k.background(static_cast<std::uint16_t>((l + 1) % 40), 32u << 20, out);
            const auto h = Clock::now();
            for (auto& t : out) k.finish_transfer(t.id, true);
            if (pass > 100) { begins.push_back(us(b - a)); backgrounds.push_back(us(h - g)); }
        }
    std::sort(begins.begin(), begins.end());
    std::sort(backgrounds.begin(), backgrounds.end());
    const auto q = [](auto& v, double x) { return v[static_cast<std::size_t>(x * static_cast<double>(v.size() - 1))]; };
    std::printf("policy %d: begin p50 %.1f us p99 %.1f us | background p50 %.1f us p99 %.1f us\n", static_cast<int>(policy),
                q(begins, .5), q(begins, .99), q(backgrounds, .5), q(backgrounds, .99));
}

int main() {
    for (int seed = 0; seed < 40; ++seed) {
        std::mt19937_64 r(static_cast<unsigned>(seed));
        Config c;
        c.layers = static_cast<std::uint16_t>(2 + r() % 5);
        c.experts = static_cast<std::uint16_t>(150 + r() % 200);
        c.max_open_tickets = static_cast<std::uint16_t>(1 + r() % 3);
        std::map<std::uint32_t, std::uint64_t> population;
        std::uint64_t minimum = 0, total = 0;
        for (int l = 0; l < c.layers; ++l) {
            c.expert_bytes.push_back(static_cast<std::uint32_t>(3 + r() % 3));
            population[c.expert_bytes.back()] += c.experts;
            total += std::uint64_t{c.expert_bytes.back()} * c.experts;
        }
        for (auto [b, n] : population) minimum += b * std::min<std::uint64_t>(n, 48u * c.max_open_tickets);
        c.ram_bytes = r() % 3 ? minimum + r() % (total + 1) : minimum;
        c.vram_bytes = r() % 4 ? r() % total : 0;
        c.policy = static_cast<Policy>(seed % 4);
        c.mode = seed / 4 % 2 ? Mode::Approximate : Mode::Exact;
        c.half_life_passes = 20;
        c.max_skipped_weight = static_cast<float>(r() % 100) / 100;
        c.min_experts_per_position = static_cast<std::uint8_t>(1 + r() % 4);
        try {
            Sim s(c, static_cast<std::uint64_t>(seed));
            s.run(10000);
        } catch (const std::exception& e) {
            std::printf("seed %d operation %llu: exception: %s\n", seed, op, e.what());
            return 1;
        }
    }
    std::printf("fuzz OK, %llu operations\n", op);
    for (int p = 0; p < 4; ++p) bench(static_cast<Policy>(p));
}
