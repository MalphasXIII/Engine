// SIMD kernels against the scalar int8 kernel and the float reference, on synthetic data.
// Weights end exactly at an inaccessible page, so any read past the matrix crashes the test.
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "quant/quant.h"

using namespace eng::quant;

static int failures = 0;
#define CHECK(c) \
    do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

struct GuardedBytes {
    uint8_t* base;
    uint8_t* data;
    explicit GuardedBytes(size_t n) {
        const size_t body = (n + 4095) / 4096 * 4096;
        base = static_cast<uint8_t*>(VirtualAlloc(nullptr, body + 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!base) std::abort();
        DWORD old;
        VirtualProtect(base + body, 4096, PAGE_NOACCESS, &old);
        data = base + body - n;
    }
    ~GuardedBytes() { VirtualFree(base, 0, MEM_RELEASE); }
    GuardedBytes(const GuardedBytes&) = delete;
};

// Random codes with block scales between 2^-11 and 2^-9, both signs.
static void fill_weights(Type t, uint8_t* w, int64_t bytes, std::mt19937& rng) {
    for (int64_t i = 0; i < bytes; ++i) w[i] = static_cast<uint8_t>(rng());
    const int64_t bb = type_traits(t)->block_bytes;
    for (int64_t i = 0; i < bytes; i += bb) {
        const unsigned h = ((4 + rng() % 2) << 10) | (rng() & 0x83ff);
        if (t == Type::IQ1_M)
            for (int j = 0; j < 4; ++j) {
                uint8_t& top = w[i + 49 + 2 * j];
                top = static_cast<uint8_t>((top & 0x0f) | (((h >> (4 * j)) & 15) << 4));
            }
        else {
            w[i] = static_cast<uint8_t>(h);
            w[i + 1] = static_cast<uint8_t>(h >> 8);
        }
    }
}

enum Shape { Gaussian, Outliers, Saturated, Zero };

static std::vector<float> make_x(Shape s, int64_t n, std::mt19937& rng) {
    std::normal_distribution<float> g;
    std::vector<float> x(static_cast<size_t>(n));
    for (float& v : x) {
        v = s == Zero ? 0.0f : s == Saturated ? 3.0f : g(rng);
        if (s == Outliers && rng() % 500 == 0) v *= 30.0f;
    }
    return x;
}

static void run(Type t, Isa isa, int64_t cols, int64_t rows, int batch, Shape shape, bool print,
                bool use_lut = true) {
    std::mt19937 rng(static_cast<unsigned>(cols * 31 + rows * 7 + batch));
    const MatVecI8Fn fn = matvec_i8_kernel(t, isa);
    const MatVecI8Fn scalar = matvec_i8_kernel(t, Isa::Scalar);
    const int64_t bytes = row_bytes(t, cols) * rows;
    GuardedBytes w(static_cast<size_t>(bytes));
    fill_weights(t, w.data, bytes, rng);

    std::vector<std::vector<float>> x, y(batch), want(batch);
    std::vector<Activation> act(batch);
    std::vector<ActivationView> views;
    std::vector<float*> yp, wp;
    for (int v = 0; v < batch; ++v) {
        x.push_back(make_x(shape, cols, rng));
        CHECK(use_lut ? act[v].quantize(x[v].data(), cols, t) : act[v].quantize(x[v].data(), cols));
        views.push_back(act[v].view());
        y[v].assign(rows + 1, 12345.0f);
        want[v].resize(rows);
        yp.push_back(y[v].data());
        wp.push_back(want[v].data());
    }
    fn(w.data, rows, views.data(), batch, yp.data());
    scalar(w.data, rows, views.data(), batch, wp.data());

    double worst = 0, e_int = 0, e_ref = 0, norm = 0;
    std::vector<float> ref(rows), row(cols);
    for (int v = 0; v < batch; ++v) {
        CHECK(y[v][rows] == 12345.0f);
        matvec_ref(t, w.data, rows, cols, x[v].data(), ref.data());
        for (int64_t r = 0; r < rows; ++r) {
            // Rounding error is judged against the sum of |w x|, not the possibly cancelled result.
            decode_row(t, w.data + r * row_bytes(t, cols), row.data(), cols);
            double mag = 0;
            for (int64_t c = 0; c < cols; ++c) mag += std::fabs(double(row[c]) * x[v][c]);
            const double diff = std::fabs(double(y[v][r]) - want[v][r]);
            if (!(diff <= 2e-6 * mag)) {
                ++failures;
                std::printf("FAIL %s %s n=%lld row %lld vec %d: %g, scalar %g, magnitude %g\n",
                            type_traits(t)->name, isa_name(isa), cols, r, v, y[v][r], want[v][r], mag);
                return;
            }
            if (mag > 0) worst = std::max(worst, diff / mag);
            e_int += diff * diff;
            e_ref += (double(y[v][r]) - ref[r]) * (double(y[v][r]) - ref[r]);
            norm += double(ref[r]) * ref[r];
        }
    }
    if (print && norm > 0)
        std::printf("%-6s %-7s %4lldx%-5lld batch %d %-9s | vs scalar int8: max %.1e of sum|wx|, rel L2 %.1e | "
                    "vs float reference: rel L2 %.2e\n",
                    type_traits(t)->name, isa_name(isa), rows, cols, batch,
                    shape == Gaussian ? "gaussian" : shape == Outliers ? "outliers" : "constant", worst,
                    std::sqrt(e_int / norm), std::sqrt(e_ref / norm));
}

static void activation() {
    std::mt19937 rng(5);
    const std::vector<float> x = make_x(Outliers, 1280, rng);
    Activation act;
    CHECK(!act.quantize(x.data(), 100));
    CHECK(act.quantize(x.data(), 1280));
    const ActivationView& v = act.view();
    for (int64_t i = 0; i < v.n; ++i) {
        const float s = v.scale[i / kActGroup];
        CHECK(std::fabs(double(s) * v.a[i] - x[i]) <= 0.5001 * s);
        CHECK(v.a[i] != -128 && v.neg[i] == 128 - v.a[i]);
    }
    // The AVX2 quantizer must give the same bits as the plain one.
    for (Shape shape : {Gaussian, Outliers, Saturated, Zero}) {
        const std::vector<float> z = make_x(shape, 5120, rng);
        Activation p, q;
        CHECK(p.quantize(z.data(), 5120, true) && q.quantize(z.data(), 5120));
        const ActivationView &s = p.view(), &t = q.view();
        CHECK(!std::memcmp(s.a, t.a, 5120) && !std::memcmp(s.neg, t.neg, 5120));
        CHECK(!std::memcmp(s.scale, t.scale, 5120 / 32));
        CHECK(!std::memcmp(s.sum32, t.sum32, 5120 / 8) && !std::memcmp(s.sum8, t.sum8, 5120 / 2));
    }
}

int main() {
    const CpuFeatures& f = cpu_features();
    std::printf("CPUID: avx2 %d, avx512 f/cd/bw/dq/vl %d, avx512_vnni %d\n", f.avx2, f.avx512, f.avx512_vnni);
    CHECK(matvec_i8_kernel(Type::Q5_K, Isa::Scalar) == nullptr);
    activation();
    for (Type t : {Type::Q1_0, Type::IQ1_S, Type::IQ1_M})
        for (Isa isa : {Isa::Avx2, Isa::Avx512}) {
            if (!matvec_i8_kernel(t, isa)) {
                std::printf("%s %s: not available on this CPU, skipped\n", type_traits(t)->name, isa_name(isa));
                continue;
            }
            for (int64_t cols : {256, 768, 2304, 5120})
                for (int batch = 1; batch <= kMaxBatch; ++batch) run(t, isa, cols, 5, batch, Gaussian, false);
            if (t == Type::Q1_0) {
                run(t, isa, 128, 3, 2, Gaussian, false);
                // 64-row tiles through the tables, remainders, and the path without tables.
                for (int64_t cols : {128, 1024, 1152, 2304, 5120})
                    for (int64_t rows : {64, 131})
                        for (int batch : {1, 3, 8}) run(t, isa, cols, rows, batch, Outliers, false);
                run(t, isa, 5120, 256, 1, Gaussian, true, false);
            }
            for (Shape s : {Gaussian, Outliers, Saturated}) run(t, isa, 5120, 256, 1, s, true);
            run(t, isa, 2304, 256, 8, Gaussian, true);
            run(t, isa, 2304, 4, 2, Zero, false);
        }
    std::printf("%s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
