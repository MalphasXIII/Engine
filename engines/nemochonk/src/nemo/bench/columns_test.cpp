// The matrix kept by columns gives the product of the matrix by rows, and turns back into it.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/columns.h"
#include "eng/cpuexp/cpu_experts.h"

using namespace eng;
using namespace eng::nemo;

int main() {
    if (!columns::supported()) { std::printf("no AVX-512: skipped\n"); return 0; }
    constexpr int kMany = 400;                             // more than the caches hold
    std::mt19937 r(1);
    std::vector<std::uint8_t> rows(columns::kBytes), back(columns::kBytes);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i % 17 ? static_cast<std::uint8_t>(r()) : static_cast<std::uint8_t>(115 + r() % 9);
    auto* c = static_cast<std::uint8_t*>(_aligned_malloc(columns::kBytes * kMany, 4096));
    for (int i = 0; i < kMany; ++i) columns::from_rows(rows.data(), c + i * columns::kBytes);
    for (int g = 0; g < 12; ++g) columns::to_rows(c, g, &back[static_cast<std::size_t>(g * 64 * columns::kRowBytes)]);
    if (std::memcmp(rows.data(), back.data(), rows.size())) { std::printf("FAILED: there and back\n"); return 1; }
    const auto fn = cpuexp::kernel(quant::Type::MXFP4, quant::best_isa());
    for (double part : {0.0, 0.12, 0.3, 1.0}) {
        std::vector<float> x(columns::kCols), y(columns::kRows), z(columns::kRows);
        for (float& v : x) v = std::uniform_real_distribution<double>()(r) < part ? std::uniform_real_distribution<float>(0, 3)(r) : 0.0f;
        quant::Activation a;
        a.quantize(x.data(), columns::kCols);
        const quant::ActivationView v = a.view();
        float* o = y.data();
        fn(rows.data(), columns::kRows, &v, 1, &o);
        columns::multiply(c, v, z.data());
        double gap = 0, size = 1e-30;
        for (std::size_t i = 0; i < y.size(); ++i) gap = std::max(gap, std::fabs(double(y[i]) - z[i])), size = std::max(size, std::fabs(double(y[i])));
        const auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < kMany; ++i) columns::multiply(c + i * columns::kBytes, v, z.data());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / kMany;
        std::printf("%3.0f %% used: relative gap %.1e, %.1f us from RAM\n", part * 100, gap / size, us);
        if (gap / size > 1e-5) { std::printf("FAILED: product\n"); return 1; }
    }
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < kMany; ++i) for (int g = 0; g < 12; ++g) columns::to_rows(c + i * columns::kBytes, g, &back[static_cast<std::size_t>(g * 64 * columns::kRowBytes)]);
    std::printf("to rows: %.0f us per expert\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / kMany);
    std::printf("passed\n");
}
