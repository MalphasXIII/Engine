// Trial: IQ1_S prepared once for the processor. The 11-bit codebook indices become 2 bits per weight, so that a
// block needs shifts instead of 32 table reads: 74 bytes per block of 256 weights instead of 50.
// Time of one matrix product per thread count and per number of vectors, weights spread over RAM.
#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "eng/par/pool.h"
#include "quant/quant.h"

using namespace eng;
using Clock = std::chrono::steady_clock;

namespace {
constexpr std::int64_t kWide = 74;

// Row layout: 64 bytes per block (weight i + 64 p of the block, p = 0..3, in bits 2p of byte i), then 10 bytes per
// block: 8 signed bytes 2 k + 1, negative when the offset is -1.125, and the binary16 scale.
void prepare(const std::uint8_t* src, std::int64_t blocks, std::uint8_t* dst) {
    std::vector<float> ref(static_cast<std::size_t>(blocks) * 256);
    quant::decode_row(quant::Type::IQ1_S, src, ref.data(), blocks * 256);
    for (std::int64_t b = 0; b < blocks; ++b) {
        const std::uint8_t* s = src + 50 * b;
        std::uint8_t* codes = dst + 64 * b;
        std::uint8_t* meta = dst + 64 * blocks + 10 * b;
        std::memset(codes, 0, 64);
        std::uint16_t d16;
        std::memcpy(&d16, s, 2);
        const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d16)));
        for (int g = 0; g < 8; ++g) {
            std::uint16_t h;
            std::memcpy(&h, s + 34 + 2 * g, 2);
            const int m = 2 * (h >> 12 & 7) + 1;
            const float shift = h >> 15 ? -1.125f : -0.875f;
            meta[g] = static_cast<std::uint8_t>(static_cast<std::int8_t>(h >> 15 ? -m : m));
            for (int i = 0; i < 32; ++i) {
                const int at = 32 * g + i;
                const int code = d == 0 ? 0 : static_cast<int>(std::lround(ref[static_cast<std::size_t>(256 * b + at)] / (d * static_cast<float>(m)) - shift));
                codes[at % 64] = static_cast<std::uint8_t>(codes[at % 64] | (code & 3) << (2 * (at / 64)));
            }
        }
        std::memcpy(meta + 8, &d16, 2);
    }
}

int far = 0, hint = 0;                           // software prefetch: bytes ahead, 0 for L1 and 1 for L2
void wide(const std::uint8_t* w, std::int64_t stride, std::int64_t rows, const quant::ActivationView* x, int batch, float* const* y) {
    const std::int64_t blocks = x[0].n / 256;
    __m512i at[4];
    for (int p = 0; p < 4; ++p) {
        alignas(64) std::uint16_t pick[32];
        for (int i = 0; i < 32; ++i) pick[i] = static_cast<std::uint16_t>(2 * p + i / 16);
        at[p] = _mm512_load_si512(pick);
    }
    const __m512i three = _mm512_set1_epi8(3);
    for (std::int64_t r = 0; r < rows; ++r, w += stride) {
        __m512 acc[8];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        const std::uint8_t* meta = w + 64 * blocks;
        for (std::int64_t b = 0; b < blocks; ++b, meta += 10) {
            if (far) {
                const char* next = reinterpret_cast<const char*>(w + 64 * b + far);
                if (hint) _mm_prefetch(next, _MM_HINT_T1); else _mm_prefetch(next, _MM_HINT_T0);
            }
            const __m512i z = _mm512_loadu_si512(w + 64 * b);
            const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(meta));
            const __m128i m8 = _mm_cvtepi8_epi16(_mm_abs_epi8(s8));
            const __m256 offset = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(m8)),
                                                _mm256_mask_blend_ps(static_cast<__mmask8>(_mm_movepi8_mask(s8)), _mm256_set1_ps(-0.875f), _mm256_set1_ps(-1.125f)));
            const __m512i wide_m = _mm512_zextsi128_si512(m8);
            __m512i g[4], m[4];
            for (int p = 0; p < 4; ++p) {
                g[p] = _mm512_and_si512(_mm512_srli_epi16(z, static_cast<unsigned>(2 * p)), three);
                m[p] = _mm512_permutexvar_epi16(at[p], wide_m);
            }
            const __m512 d = _mm512_cvtph_ps(_mm256_broadcastw_epi16(_mm_loadu_si16(meta + 8)));
            for (int v = 0; v < batch; ++v) {
                const std::int8_t* a = x[v].a + 256 * b;
                const float* s = x[v].scale + 2 * b;
                __m512 inner = _mm512_zextps256_ps512(_mm256_mul_ps(offset, _mm256_load_ps(x[v].sum32 + 8 * b)));
                for (int h = 0; h < 2; ++h) {
                    const __m512i s0 = _mm512_madd_epi16(_mm512_maddubs_epi16(g[2 * h], _mm512_load_si512(a + 128 * h)), m[2 * h]);
                    const __m512i s1 = _mm512_madd_epi16(_mm512_maddubs_epi16(g[2 * h + 1], _mm512_load_si512(a + 128 * h + 64)), m[2 * h + 1]);
                    inner = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1)), _mm512_set1_ps(s[h]), inner);
                }
                acc[v] = _mm512_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(acc[v]);
    }
}

constexpr std::int64_t kBand = 64;
struct Run {
    const std::uint8_t* w;
    std::int64_t stride;
    const quant::ActivationView* x;
    int batch;
    bool is_wide, cached;   // cached: every task reads the same band, so the weights stay near the core
    static void task(void* self, std::int64_t i, int) {
        const Run& u = *static_cast<Run*>(self);
        alignas(64) float out[8 * kBand];
        float* y[8];
        for (int v = 0; v < 8; ++v) y[v] = out + v * kBand;
        const std::uint8_t* at = u.w + (u.cached ? 0 : i * kBand * u.stride);
        if (u.is_wide) wide(at, u.stride, kBand, u.x, u.batch, y);
        else quant::matvec_i8_kernel(quant::Type::IQ1_S, quant::best_isa())(at, kBand, u.x, u.batch, y);
    }
};
}  // namespace

int main() {
    constexpr std::int64_t cols = 5120, blocks = cols / 256, rows = 2304, copies = 300;   // 690 MB and 1.05 GB
    const std::int64_t narrow = 50 * blocks, broad = (kWide * blocks + 63) / 64 * 64;
    std::mt19937_64 r(1);
    std::vector<std::uint8_t> one(static_cast<std::size_t>(narrow * rows)), ready(static_cast<std::size_t>(broad * rows));
    for (auto& v : one) v = static_cast<std::uint8_t>(r());
    for (std::int64_t i = 0; i < rows * blocks; ++i) one[static_cast<std::size_t>(50 * i + 1)] = static_cast<std::uint8_t>(0x1c + r() % 4);   // ordinary scales
    for (std::int64_t i = 0; i < rows; ++i) prepare(&one[static_cast<std::size_t>(i * narrow)], blocks, &ready[static_cast<std::size_t>(i * broad)]);
    auto* a = static_cast<std::uint8_t*>(_aligned_malloc(static_cast<std::size_t>(narrow * rows * copies), 64));
    auto* b = static_cast<std::uint8_t*>(_aligned_malloc(static_cast<std::size_t>(broad * rows * copies), 64));
    if (!a || !b) return 1;
    for (std::int64_t c = 0; c < copies; ++c) {
        std::memcpy(a + c * narrow * rows, one.data(), one.size());
        std::memcpy(b + c * broad * rows, ready.data(), ready.size());
    }
    std::vector<quant::Activation> q(8);
    std::vector<quant::ActivationView> x;
    std::normal_distribution<float> normal;
    for (auto& v : q) {
        std::vector<float> f(cols);
        for (float& e : f) e = normal(r);
        v.quantize(f.data(), cols);
        x.push_back(v.view());
    }
    {
        std::vector<float> y1(8 * rows), y2(8 * rows);
        float *p1[8], *p2[8];
        for (int v = 0; v < 8; ++v) p1[v] = y1.data() + v * rows, p2[v] = y2.data() + v * rows;
        quant::matvec_i8_kernel(quant::Type::IQ1_S, quant::best_isa())(one.data(), rows, x.data(), 8, p1);
        wide(ready.data(), broad, rows, x.data(), 8, p2);
        double worst = 0, size = 0;
        for (std::size_t i = 0; i < y1.size(); ++i) worst = std::max(worst, std::fabs(double{y1[i]} - y2[i])), size = std::max(size, std::fabs(double{y1[i]}));
        std::printf("largest difference %.3g for values up to %.3g; %.0f %% more memory\n", worst, size, 100.0 * (static_cast<double>(broad) / static_cast<double>(narrow) - 1));
    }
    std::printf("microseconds per matrix of %lld x %lld (an expert has three), one after the other from RAM\n", static_cast<long long>(rows), static_cast<long long>(cols));
    struct Case { int far, hint; };
    constexpr Case cases[] = {{0, 0}, {512, 0}, {1536, 0}, {3072, 0}, {6144, 0}, {1536, 1}, {3072, 1}, {6144, 1}, {12288, 1}};
    constexpr int kCases = static_cast<int>(std::size(cases));
    std::printf("columns: now | prepared, with prefetch at");
    for (const Case& c : cases) std::printf(" %d/L%d", c.far, c.hint + 1);
    std::printf(" | prepared, from cache\n");
    for (const int threads : {1, 4, 8}) {
        par::Pool pool({threads});
        for (const int batch : {1, 2, 3, 4, 6}) {
            double best[kCases + 2];
            std::fill(best, best + kCases + 2, 1e9);
            for (int turn = 0; turn < 6; ++turn)
                for (int k = 0; k < kCases + 2; ++k) {
                    const bool w = k > 0;
                    const Case c = k >= 1 && k <= kCases ? cases[k - 1] : Case{0, 0};
                    far = c.far, hint = c.hint;
                    Run run{w ? b : a, w ? broad : narrow, x.data(), batch, w, k == kCases + 1};
                    const auto t = Clock::now();
                    pool.start(copies * rows / kBand, Run::task, &run);
                    pool.finish();
                    best[k] = std::min(best[k], std::chrono::duration<double, std::micro>(Clock::now() - t).count() / copies);
                }
            std::printf("%d threads, %d vectors: %5.0f |", threads, batch, best[0]);
            for (int k = 1; k <= kCases; ++k) std::printf(" %5.0f", best[k]);
            std::printf(" | %5.0f\n", best[kCases + 1]);
            std::fflush(stdout);
        }
    }
    return 0;
}
