// usage: cpuexp_bench [quick]: time per expert. The weights are spread over 1.5 GB, so they come from RAM.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "eng/cpuexp/cpu_experts.h"

using namespace eng;
using quant::Type;
using Clock = std::chrono::steady_clock;

int main(int argc, char**) {
    constexpr std::int64_t dim = 5120, ffn = 2304;
    constexpr std::size_t kBytes = std::size_t{3} << 29;
    auto* mem = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, kBytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!mem) return 1;
    std::mt19937_64 r(1);
    for (std::size_t i = 0; i < kBytes; i += 8) {
        const std::uint64_t v = r() & 0x3f3f3f3f3f3f3f3full;
        std::memcpy(mem + i, &v, 8);
    }
    std::vector<float> x(8 * dim), out(8 * dim);
    for (float& v : x) v = static_cast<float>(static_cast<double>(r() % 2001) / 1000 - 1);
    struct Mix { const char* name; Type gate, down; };
    const Mix mixes[] = {{"Q1_0", Type::Q1_0, Type::Q1_0}, {"IQ1_S", Type::IQ1_S, Type::IQ1_S}, {"IQ1_S + IQ1_M", Type::IQ1_S, Type::IQ1_M},
                         {"IQ1_S + IQ2_XXS", Type::IQ1_S, Type::IQ2_XXS}, {"IQ2_XXS", Type::IQ2_XXS, Type::IQ2_XXS},
                         {"IQ2_XS", Type::IQ2_XS, Type::IQ2_XS}, {"MXFP4", Type::MXFP4, Type::MXFP4}};
    std::printf("%-16s %7s %7s %9s %9s %7s\n", "weights", "threads", "experts", "positions", "ms/expert", "GB/s");
    for (const Mix& m : mixes) {
        // Exponents of real weights: random ones would mostly measure denormal numbers.
        if (m.gate == Type::MXFP4)
            for (std::size_t i = 0; i < kBytes; ++i)
                if (i % 17 < 1) mem[i] = 118;
        const auto up = static_cast<std::size_t>(quant::row_bytes(m.gate, dim) * ffn), down = static_cast<std::size_t>(quant::row_bytes(m.down, ffn) * dim);
        const std::size_t size = 2 * up + down;
        for (int threads : {4, 8, 1}) {
            if (argc > 1 && threads != 4) continue;
            par::Pool pool({threads});
            cpuexp::CpuExperts cpu(pool, {});
            for (int experts : {1, 6, 20})
                for (std::uint32_t npos : {1u, 2u, 4u, 8u}) {
                    if (threads == 1 && (experts != 1 || npos > 1)) continue;
                    std::vector<double> t;
                    std::size_t at = 0;
                    for (int k = 0; k < (experts == 1 ? 60 : 12); ++k) {
                        std::vector<cpuexp::Job> jobs;
                        for (int e = 0; e < experts; ++e) {
                            if (at + size > kBytes) at = 0;
                            jobs.push_back({{m.gate, mem + at}, {m.gate, mem + at + up}, {m.down, mem + at + 2 * up},
                                            static_cast<std::uint8_t>((1u << npos) - 1), {1, 1, 1, 1, 1, 1, 1, 1}});
                            at += size;
                        }
                        const auto t0 = Clock::now();
                        cpu.set_input(x.data(), npos);
                        cpu.start(jobs);
                        cpu.finish(out.data());
                        t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                    }
                    std::sort(t.begin(), t.end());
                    const double ms = t[t.size() / 2] / experts;
                    std::printf("%-16s %7d %7d %9u %9.3f %7.1f\n", m.name, threads, experts, npos, ms, static_cast<double>(size) / 1e6 / ms);
                }
        }
    }
    return 0;
}
