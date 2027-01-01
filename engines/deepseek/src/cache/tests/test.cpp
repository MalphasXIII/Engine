#include "eng/cache/trace.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>
using namespace eng::cache;

namespace {
bool measure = false;
std::size_t allocations = 0;
void check(bool value) { if (!value) throw std::runtime_error("cache test assertion failed"); }
template<class F> void invalid(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument");
}
}
void* operator new(std::size_t size) {
    if (measure) ++allocations;
    if (auto* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() try {
    Config cfg;
    cfg.layers = 1; cfg.experts = 128; cfg.expert_bytes = {5};
    cfg.ram_bytes = 96 * 5; cfg.policy = Policy::Lru;
    for (auto bytes : {0, 1, 479}) {
        auto bad = cfg; bad.ram_bytes = static_cast<std::uint64_t>(bytes);
        invalid([&] { Cache c(bad); });
    }
    Cache cache(cfg);
    check(cache.slot_count(Tier::Ram, 0) == 96 && cache.size_class_count() == 1);
    Plan a, b;
    const Selection selection{9, 0, 1};
    cache.begin(0, std::span(&selection, 1), a);
    cache.begin(0, std::span(&selection, 1), b);
    check(a.transfers.size() == 1 && b.transfers.empty() && a.items[0].transfer == b.items[0].transfer);
    cache.finish_transfer(a.items[0].transfer, false);
    check(!cache.where({0, 9}));
    invalid([&] { cache.finish_transfer(a.items[0].transfer, false); });
    cache.end(a.ticket);
    cache.end(b.ticket);

    std::array<int, 96> owners{};
    owners.fill(-1);
    std::array<std::uint64_t, 128> last{};
    std::mt19937 rng(5423);
    Cache reference(cfg);
    reference.begin(0, std::span(&selection, 1), a);
    reference.finish_transfer(a.items[0].transfer, false);
    reference.end(a.ticket);
    std::uint64_t hits = 0, misses = 0;
    for (std::uint64_t pass = 0; pass < 1000000; ++pass) {
        const auto id = static_cast<std::uint16_t>(rng() % 128);
        const Selection request{id, 0, 1};
        int slot = -1;
        for (int i = 0; i < 96; ++i) if (owners[i] == id) { slot = i; break; }
        const bool hit = slot >= 0;
        if (hit) ++hits;
        else {
            ++misses;
            for (int i = 0; i < 96; ++i) {
                if (owners[i] < 0) { slot = i; break; }
                if (slot < 0 || last[owners[i]] < last[owners[slot]]) slot = i;
            }
        }
        measure = true;
        reference.begin(0, std::span(&request, 1), a);
        check(a.items[0].slot.index == static_cast<std::uint32_t>(slot));
        check(a.items[0].action == (hit ? Action::Cpu : Action::LoadCpu));
        if (!hit) {
            check(!reference.where({0, id}));
            reference.finish_transfer(a.transfers[0].id, true);
            if (owners[slot] >= 0) check(!reference.where({0, static_cast<std::uint16_t>(owners[slot])}));
            owners[slot] = id;
        }
        reference.end(a.ticket);
        measure = false;
        last[id] = pass + 1;
        check(reference.where({0, id}) == a.items[0].slot);
    }
    check(allocations == 0 && reference.stats().ram_hits == hits && reference.stats().misses == misses + 1);
    auto usage = reference.save_usage();
    check(cache.load_usage(usage));
    usage[20] ^= 1;
    check(!cache.load_usage(usage));
    check(!cache.load_usage(std::span(usage).first(21)));

    cfg.mode = Mode::Approximate;
    cfg.min_experts_per_position = 3;
    cfg.max_skipped_weight = .35f;
    Cache approx(cfg);
    std::array<Selection, 7> choices{{{0,0,0}, {1,0,1}, {2,0,2}, {3,0,2}, {4,0,4}, {5,0,5}, {0,1,1}}};
    approx.begin(0, choices, a);
    int computed = 0;
    float dropped = 0;
    for (const auto& item : a.items) {
        if (item.compute_mask & 1) ++computed;
        if (item.skip_mask & 1) dropped += choices[item.expert].weight;
        if (item.expert == 0) check(item.compute_mask == 3);
    }
    check(computed >= 3 && dropped <= .35f * 14);
    approx.end(a.ticket);
    for (const auto& t : a.transfers) approx.finish_transfer(t.id, true);
    const auto path = std::filesystem::temp_directory_path() / "eng-cache-trace-test.ert";
    Trace trace{1, 128, 1, {{7, 0, 1, {selection}}}};
    write_trace(path, trace);
    check(read_trace(path).records.at(0).selections.at(0).expert == 9);
    std::ofstream(path, std::ios::binary | std::ios::app).put('x');
    bool malformed = false;
    try { static_cast<void>(read_trace(path)); } catch (const std::runtime_error&) { malformed = true; }
    std::filesystem::remove(path);
    check(malformed);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
