// AVX2 kernels. Built with /arch:AVX2; only called after a CPUID check.
//
// IQ2: the codebook entries g (8, 25 or 43) are the unsigned operand of maddubs, the activations with
//   the weight's sign the signed one. Largest 16-bit pair sum: 2 * 43 * 127 = 10922 < 32768.
//   The scale 2k+1 (31 at most) is applied by the 16 -> 32 bit madd: 2 * 10922 * 31 < 2^20.
//
// MXFP4: the same with the doubled magnitudes, 12 at most, read by one byte shuffle.
//   Largest pair sum: 2 * 12 * 127 = 3048.
//   The scale 2^(e-127) / 2 is built from the exponent bits; e = 0 gives 0 instead of a denormal.
#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace eng::cpuexp::detail {
namespace {

using quant::ActivationView;

float sum_lanes(__m256 v) {
    const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_movehdup_ps(d)));
}
uint16_t load16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
uint32_t load32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

// 7 sign bits per byte -> 8, the last one making the number of ones even.
uint32_t complete_signs(uint32_t s) {
    uint32_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p & 0x01010101u) << 7);
}
// Byte i: -1 if bit i of s is set, else +1.
__m256i sign_bytes(uint32_t s) {
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3,
                                            3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(s)), spread);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b, bit), bit), _mm256_set1_epi8(1));
}

// Blocks of 256 values: decode(p, grid, sign, m16) fills 8 groups of 32 elements.
template <int kBytes, class Decode>
void iq2_rows(const uint8_t* w, int64_t rows, const ActivationView* x, int batch, float* const* y, Decode decode) {
    const int64_t blocks = x[0].n / 256;
    for (int64_t r = 0; r < rows; ++r) {
        __m256 acc[quant::kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm256_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += kBytes) {
            __m256i grid[8], sign[8], m16[8];
            decode(w, grid, sign, m16);
            const __m256 d = _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(static_cast<short>(load16(w)))), _mm256_set1_ps(0.125f));
            for (int v = 0; v < batch; ++v) {
                const int8_t* a = x[v].a + 256 * b;
                const float* s = x[v].scale + 2 * b;
                __m256 inner = _mm256_setzero_ps();
                for (int h = 0; h < 2; ++h) {
                    __m256i sum = _mm256_setzero_si256();
                    for (int g = 4 * h; g < 4 * h + 4; ++g) {
                        const __m256i ax = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + 32 * g));
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(grid[g], _mm256_sign_epi8(ax, sign[g])), m16[g]));
                    }
                    inner = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(s[h]), inner);
                }
                acc[v] = _mm256_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = sum_lanes(acc[v]);
    }
}

__m256i four(const uint64_t* table, unsigned a, unsigned b, unsigned c, unsigned d) {
    return _mm256_setr_epi64x(static_cast<long long>(table[a]), static_cast<long long>(table[b]),
                              static_cast<long long>(table[c]), static_cast<long long>(table[d]));
}

}  // namespace

ENG_CPUEXP_KERNEL(iq2_xxs_avx2) {
    iq2_rows<66>(w, rows, x, batch, y, [](const uint8_t* p, __m256i* grid, __m256i* sign, __m256i* m16) {
        p += 2;
        for (int g = 0; g < 8; ++g, p += 8) {
            const uint32_t hi = load32(p + 4);
            grid[g] = four(quant::iq2xxs_grid, p[0], p[1], p[2], p[3]);
            sign[g] = sign_bytes(complete_signs(_pdep_u32(hi, 0x7f7f7f7fu)));
            m16[g] = _mm256_set1_epi16(static_cast<short>(2 * (hi >> 28) + 1));
        }
    });
}

ENG_CPUEXP_KERNEL(iq2_xs_avx2) {
    iq2_rows<74>(w, rows, x, batch, y, [](const uint8_t* p, __m256i* grid, __m256i* sign, __m256i* m16) {
        for (int g = 0; g < 8; ++g) {
            const uint8_t* q = p + 2 + 8 * g;
            const unsigned q0 = load16(q), q1 = load16(q + 2), q2 = load16(q + 4), q3 = load16(q + 6);
            grid[g] = four(quant::iq2xs_grid, q0 & 511, q1 & 511, q2 & 511, q3 & 511);
            sign[g] = sign_bytes(complete_signs((q0 >> 9) | (q1 >> 9 << 8) | (q2 >> 9 << 16) | (q3 >> 9 << 24)));
            const unsigned k = p[66 + g];
            m16[g] = _mm256_setr_m128i(_mm_set1_epi16(static_cast<short>(2 * (k & 15) + 1)),
                                       _mm_set1_epi16(static_cast<short>(2 * (k >> 4) + 1)));
        }
    });
}

ENG_CPUEXP_KERNEL(mxfp4_avx2) {
    const int64_t quads = x[0].n / 128;  // 4 weight blocks of 32, one activation group
    const __m256i table = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m256i signs = _mm256_broadcastsi128_si256(_mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1));
    const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
    for (int64_t r = 0; r < rows; ++r) {
        __m256 acc[quant::kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm256_setzero_ps();
        for (int64_t b = 0; b < quads; ++b, w += 68) {
            const __m128i e = _mm_setr_epi32(w[0], w[17], w[34], w[51]);
            const __m128 ws = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(e, 23)), _mm_set1_ps(0.5f));
            alignas(16) float scale[4];
            _mm_store_ps(scale, ws);
            __m256i u[4], sign[4];
            for (int i = 0; i < 4; ++i) {
                const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 17 * i + 1));
                const __m256i code = _mm256_and_si256(_mm256_setr_m128i(c, _mm_srli_epi16(c, 4)), nibble);
                u[i] = _mm256_shuffle_epi8(table, code);
                sign[i] = _mm256_shuffle_epi8(signs, code);
            }
            for (int v = 0; v < batch; ++v) {
                __m256 inner = _mm256_setzero_ps();
                for (int i = 0; i < 4; ++i) {
                    const __m256i ax = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[v].a + 128 * b + 32 * i));
                    const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(u[i], _mm256_sign_epi8(ax, sign[i])), ones);
                    inner = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(scale[i]), inner);
                }
                acc[v] = _mm256_fmadd_ps(inner, _mm256_set1_ps(x[v].scale[b]), acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = sum_lanes(acc[v]);
    }
}

void swiglu_avx2(const float* gate, const float* up, int64_t n, float limit, float* h) {
    const float top = limit > 0 ? limit : 3.0e38f;
    const __m256 hi = _mm256_set1_ps(top), lo = _mm256_set1_ps(-top), one = _mm256_set1_ps(1.0f);
    const __m256 c7 = _mm256_set1_ps(1.0f / 5040), c6 = _mm256_set1_ps(1.0f / 720), c5 = _mm256_set1_ps(1.0f / 120);
    const __m256 c4 = _mm256_set1_ps(1.0f / 24), c3 = _mm256_set1_ps(1.0f / 6), c2 = _mm256_set1_ps(0.5f);
    for (int64_t i = 0; i < n; i += 8) {
        const __m256 g = _mm256_min_ps(_mm256_loadu_ps(gate + i), hi);
        const __m256 u = _mm256_max_ps(_mm256_min_ps(_mm256_loadu_ps(up + i), hi), lo);
        // e^-g = 2^k e^r, |r| <= ln2 / 2; the Taylor remainder is below 1e-8.
        const __m256 t = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), g), _mm256_set1_ps(87.0f)), _mm256_set1_ps(-87.0f));
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(t, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), t);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
        __m256 p = _mm256_fmadd_ps(c7, r, c6);
        p = _mm256_fmadd_ps(p, r, c5);
        p = _mm256_fmadd_ps(p, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, one);
        p = _mm256_fmadd_ps(p, r, one);
        const __m256 scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23));
        _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_div_ps(g, _mm256_fmadd_ps(p, scale, one)), u));
    }
}

void add_scaled_avx2(float* sum, const float* y, float w, int64_t n) {
    const __m256 k = _mm256_set1_ps(w);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(sum + i, _mm256_fmadd_ps(k, _mm256_loadu_ps(y + i), _mm256_loadu_ps(sum + i)));
    for (; i < n; ++i) _mm_store_ss(sum + i, _mm_fmadd_ss(_mm_set_ss(w), _mm_load_ss(y + i), _mm_load_ss(sum + i)));
}

}  // namespace eng::cpuexp::detail
