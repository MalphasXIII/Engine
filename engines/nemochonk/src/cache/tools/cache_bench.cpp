#include "eng/cache/cache.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
using namespace eng::cache;
int main() {
    Config cfg;
    cfg.expert_bytes.assign(cfg.layers, 6u << 20);
    cfg.ram_bytes = 44ull << 30;
    cfg.vram_bytes = 8ull << 30;
    Cache cache(cfg);
    Plan plan;
    std::array<Selection, 48> selections{};
    std::vector<double> timings;
    timings.reserve(10000);
    for (unsigned pass = 0; pass < 10100; ++pass) {
        for (unsigned i = 0; i < selections.size(); ++i)
            selections[i] = {static_cast<std::uint16_t>((pass * 43 + i * 19) % 384), static_cast<std::uint8_t>(i / 6), 1.f};
        const auto start = std::chrono::steady_clock::now();
        cache.begin(static_cast<std::uint16_t>(pass % cfg.layers), selections, plan);
        const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (pass >= 100) timings.push_back(elapsed);
        for (const auto& t : plan.transfers) cache.finish_transfer(t.id, true);
        cache.end(plan.ticket);
    }
    std::sort(timings.begin(), timings.end());
    std::cout << "begin us p50 " << timings[4999] << " p99 " << timings[9899] << '\n';
}
