// An expert applied to many positions at once: right against decoded weights, then timed from RAM, one expert per thread.
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/block.h"
#include "../src/columns.h"
#include "eng/par/pool.h"

using namespace eng;
using namespace eng::nemo;

int main() {
    if (!columns::supported()) { std::printf("no AVX-512: skipped\n"); return 0; }
    constexpr int kMany = 320, kIn = 768, kHidden = 4096;
    std::mt19937 r(1);
    std::normal_distribution<float> g;
    std::vector<std::uint8_t> rows(columns::kBytes);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i % 17 ? static_cast<std::uint8_t>(r()) : static_cast<std::uint8_t>(115 + r() % 9);
    auto* up = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, 2 * columns::kBytes * kMany, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    auto* down = up + columns::kBytes * kMany;
    for (int i = 0; i < kMany; ++i) std::copy(rows.begin(), rows.end(), up + i * columns::kBytes), columns::from_rows(rows.data(), down + i * columns::kBytes);
    {
        constexpr int n = 9;
        std::vector<float> x(n * kIn), h(n * kHidden), y(n * kIn), w(kHidden);
        for (float& v : x) v = g(r);
        const float* at[n];
        for (int v = 0; v < n; ++v) at[v] = &x[v * kIn];
        block::Expert::first(up, at, n, h.data());
        double worst = 0, size = 0;
        for (int row = 0; row < kHidden; row += 37) {
            quant::decode_row(quant::Type::MXFP4, up + row * (kIn / 32 * 17), w.data(), kIn);
            for (int v = 0; v < n; ++v) {
                double s = 0;
                for (int i = 0; i < kIn; ++i) s += double{w[i]} * x[v * kIn + i];
                s = 16 * std::tanh(std::max(s, 0.0) / 16), s *= s;
                worst = std::max(worst, std::fabs(s - h[v * kHidden + row])), size = std::max(size, s);
            }
        }
        std::printf("first half: relative gap %.1e\n", worst / size);
        bool bad = worst / size > 2e-3;                    // the ceiling of the activation is approximate
        for (float& v : h) v = r() % 100 < 15 ? std::fabs(g(r)) : 0.0f;
        block::Expert::second(down, h.data(), n, y.data());
        worst = size = 0;
        for (int row = 0; row < kIn; ++row) {
            quant::decode_row(quant::Type::MXFP4, rows.data() + row * columns::kRowBytes, w.data(), kHidden);
            for (int v = 0; v < n; ++v) {
                double s = 0;
                for (int i = 0; i < kHidden; ++i) s += double{w[i]} * h[v * kHidden + i];
                worst = std::max(worst, std::fabs(s - y[v * kIn + row])), size = std::max(size, std::fabs(s));
            }
        }
        std::printf("second half: relative gap %.1e\n", worst / size);
        if (bad || worst / size > 1e-5) { std::printf("FAILED\n"); return 1; }
    }
    for (int threads : {4, 8}) {
        par::Pool pool({.threads = threads});
        for (int n : {1, 2, 4, 8, 16, 32}) {
            struct Room { std::vector<float> x, h, y; };
            std::vector<Room> rooms(static_cast<std::size_t>(threads));
            for (Room& m : rooms) {
                m.x.resize(n * kIn), m.h.resize(n * kHidden), m.y.resize(n * kIn);
                for (float& v : m.x) v = g(r);
            }
            std::vector<float> sparse(n * kHidden);
            for (float& v : sparse) v = r() % 100 < 15 ? 1.0f : 0.0f;
            double t[2] = {1e9, 1e9};
            for (int turn = 0; turn < 3; ++turn)
                for (int half = 0; half < 2; ++half) {
                    const auto t0 = std::chrono::steady_clock::now();
                    pool.for_each(kMany, [&](std::int64_t e, int w) {
                        Room& m = rooms[static_cast<std::size_t>(w)];
                        const float* at[32];
                        for (int v = 0; v < n; ++v) at[v] = &m.x[static_cast<std::size_t>(v) * kIn];
                        if (half) block::Expert::second(down + e * columns::kBytes, sparse.data(), n, m.y.data());
                        else block::Expert::first(up + e * columns::kBytes, at, n, m.h.data());
                    });
                    t[half] = std::min(t[half], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kMany);
                }
            std::printf("%d threads, %2d positions: %.0f + %.0f = %.0f us per expert, %.1f per use\n", threads, n, t[0], t[1], t[0] + t[1], (t[0] + t[1]) / n);
        }
    }
    std::printf("passed\n");
}
