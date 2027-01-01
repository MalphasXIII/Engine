#include <algorithm>

#include "weights.h"

static double worst = 0;

// Differences are measured against the norm of the terms, sqrt(sum (w x)^2), as rounding is.
static void compare(Type t, std::int64_t rows, std::int64_t n, int batch, const std::uint8_t* w, const std::vector<quant::ActivationView>& v) {
    std::vector<std::vector<float>> ref(batch, std::vector<float>(rows)), got = ref;
    float *pr[8], *pg[8];
    for (int b = 0; b < batch; ++b) pr[b] = ref[b].data(), pg[b] = got[b].data();
    cpuexp::kernel(t, Isa::Scalar)(w, rows, v.data(), batch, pr);
    std::vector<float> row(n);
    for (Isa isa : {Isa::Avx2, Isa::Avx512}) {
        const auto fn = cpuexp::kernel(t, isa);
        if (!fn) { std::printf("%s skipped\n", quant::isa_name(isa)); continue; }
        fn(w, rows, v.data(), batch, pg);
        for (std::int64_t r = 0; r < rows; ++r) {
            quant::decode_row(t, w + r * quant::row_bytes(t, n), row.data(), n);
            for (int b = 0; b < batch; ++b) {
                double norm = 0;
                for (std::int64_t c = 0; c < n; ++c) {
                    const double e = double(row[c]) * v[b].scale[c / 128] * v[b].a[c];
                    norm += e * e;
                }
                const double d = std::abs(double(ref[b][r]) - got[b][r]) / std::max(std::sqrt(norm), 1e-30);
                worst = std::max(worst, d);
                CHECK(d <= 2e-6);
            }
        }
    }
}

int main() {
    std::mt19937 r(3);
    std::normal_distribution<float> g;
    for (Type t : {Type::IQ2_XXS, Type::IQ2_XS, Type::MXFP4}) {
        worst = 0;
        for (std::int64_t n : {256, 2304, 5120})
            for (std::int64_t rows : {1, 3, 64, 2304}) {
                if (rows == 2304 && n != 2304) continue;
                for (int batch = 1; batch <= 8; ++batch) {
                    if (rows == 2304 && batch != 1 && batch != 5) continue;
                    const auto bytes = rows * quant::row_bytes(t, n);
                    Guarded w(bytes);
                    randomize(t, w.data, bytes, r);
                    std::vector<quant::Activation> a(batch);
                    std::vector<quant::ActivationView> v;
                    for (int b = 0; b < batch; ++b) {
                        std::vector<float> x(n);
                        for (float& f : x) f = b == 3 ? 0.0f : g(r) * (r() % 300 == 0 ? 25.0f : 1.0f);
                        a[b].quantize(x.data(), n);
                        v.push_back(a[b].view());
                    }
                    compare(t, rows, n, batch, w.data, v);
                }
            }
        // Extremes: every activation at +-127, with signs that add up or alternate; largest codes and scales.
        for (int mode = 0; mode < 4; ++mode) {
            const std::int64_t n = 512, bytes = quant::row_bytes(t, n), bb = quant::type_traits(t)->block_bytes;
            Guarded w(bytes);
            std::memset(w.data, 0xff, bytes);
            const auto largest = std::max_element(quant::iq2xxs_grid, quant::iq2xxs_grid + 256) - quant::iq2xxs_grid;
            for (std::int64_t i = 0; i < bytes; i += bb) {
                if (t == Type::MXFP4) {
                    w.data[i] = 127;
                    std::memset(w.data + i + 1, mode & 1 ? 0xff : 0x77, 16);
                    continue;
                }
                w.data[i] = 0, w.data[i + 1] = 0x3c;
                if (t == Type::IQ2_XXS)
                    for (int k = 0; k < 8; ++k) std::memset(w.data + i + 2 + 8 * k, static_cast<int>(largest), 4);
            }
            std::vector<float> d(n), x(n);
            quant::decode_row(t, w.data, d.data(), n);
            for (std::int64_t i = 0; i < n; ++i) x[i] = mode < 2 ? (d[i] < 0 ? -1.0f : 1.0f) : (i % 2 ? -1.0f : 1.0f);
            quant::Activation a;
            a.quantize(x.data(), n);
            compare(t, 1, n, 1, w.data, {a.view()});
        }
        std::printf("%s: largest difference %.2e\n", quant::type_traits(t)->name, worst);
    }
    // Hand-made MXFP4 blocks.
    std::uint8_t b[51] = {};
    b[0] = 127, b[17] = 128, b[34] = 126;
    for (int i = 0; i < 16; ++i) b[1 + i] = static_cast<std::uint8_t>(i | (15 - i) << 4), b[18 + i] = 0x97, b[35 + i] = 0x0f;
    float y[96];
    CHECK(quant::decode_row(Type::MXFP4, b, y, 96));
    const float v[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int i = 0; i < 16; ++i) {
        CHECK(y[i] == v[i] && y[16 + i] == v[15 - i]);
        CHECK(y[32 + i] == 12 && y[48 + i] == -1);
        CHECK(y[64 + i] == -3 && y[80 + i] == 0);
    }
    std::printf(failures ? "%d failures\n" : "all passed\n", failures);
    return failures != 0;
}
