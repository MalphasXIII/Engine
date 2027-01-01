// AVX-512 F/BW/VL/DQ kernels, no VNNI. Built with /arch:AVX512; only called after a CPUID check.
// The arithmetic and its bounds are explained in kernels_avx2.cpp.
#include <immintrin.h>

#include "kernels.h"

namespace eng::cpuexp::detail {
namespace {

using quant::ActivationView;

// 32 bytes of 7 sign bits -> four 64-bit masks; bit 7 of each byte makes the number of ones even.
void complete_signs(__m256i s, uint64_t* masks) {
    const __m256i odd = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i low = _mm256_set1_epi8(15);
    const __m256i fold = _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), low);
    _mm256_store_si256(reinterpret_cast<__m256i*>(masks), _mm256_or_si256(s, _mm256_shuffle_epi8(odd, fold)));
}

// Blocks of 256 values: decode(p, grid, minus, m16) fills 4 groups of 64 elements.
template <int kBytes, class Decode>
void iq2_rows(const uint8_t* w, int64_t rows, const ActivationView* x, int batch, float* const* y, Decode decode) {
    const int64_t blocks = x[0].n / 256;
    const __m512i zero = _mm512_setzero_si512();
    for (int64_t r = 0; r < rows; ++r) {
        __m512 acc[quant::kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += kBytes) {
            __m512i grid[4], m16[4];
            alignas(32) uint64_t minus[4];
            decode(w, grid, minus, m16);
            const __m512 d = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_broadcastw_epi16(_mm_loadu_si16(w))), _mm512_set1_ps(0.125f));
            for (int v = 0; v < batch; ++v) {
                const int8_t* a = x[v].a + 256 * b;
                const float* s = x[v].scale + 2 * b;
                const auto group = [&](int g) {
                    const __m512i ax = _mm512_load_si512(a + 64 * g);
                    return _mm512_madd_epi16(_mm512_maddubs_epi16(grid[g], _mm512_mask_sub_epi8(ax, minus[g], zero, ax)), m16[g]);
                };
                __m512 inner = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(group(0), group(1))), _mm512_set1_ps(s[0]));
                inner = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(group(2), group(3))), _mm512_set1_ps(s[1]), inner);
                acc[v] = _mm512_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(acc[v]);
    }
}

}  // namespace

ENG_CPUEXP_KERNEL(iq2_xxs_avx512) {
    alignas(64) uint16_t pick[4][32];
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 32; ++i) pick[p][i] = static_cast<uint16_t>(2 * p + i / 16);
    const __m512i four0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i four1 = _mm512_add_epi32(four0, _mm512_set1_epi32(4));
    const __m512i shift = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 7, 14, 21));
    iq2_rows<66>(w, rows, x, batch, y, [&](const uint8_t* p, __m512i* grid, uint64_t* minus, __m512i* m16) {
        const __m512i q = _mm512_loadu_si512(p + 2);
        const __m512i hi = _mm512_zextsi256_si512(_mm512_cvtepi64_epi32(_mm512_srli_epi64(q, 32)));
        alignas(32) uint8_t at[32];  // the indices, one byte each
        _mm256_store_si256(reinterpret_cast<__m256i*>(at), _mm512_cvtepi64_epi32(q));
        for (int g = 0; g < 4; ++g)
            grid[g] = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(at + 8 * g))),
                                             quant::iq2xxs_grid, 8);
        const __m128i s0 = _mm512_cvtepi32_epi8(_mm512_srlv_epi32(_mm512_permutexvar_epi32(four0, hi), shift));
        const __m128i s1 = _mm512_cvtepi32_epi8(_mm512_srlv_epi32(_mm512_permutexvar_epi32(four1, hi), shift));
        complete_signs(_mm256_and_si256(_mm256_setr_m128i(s0, s1), _mm256_set1_epi8(127)), minus);
        const __m128i k = _mm512_cvtepi64_epi16(_mm512_srli_epi64(q, 60));
        const __m512i m = _mm512_zextsi128_si512(_mm_add_epi16(_mm_add_epi16(k, k), _mm_set1_epi16(1)));
        for (int g = 0; g < 4; ++g) m16[g] = _mm512_permutexvar_epi16(_mm512_load_si512(pick[g]), m);
    });
}

ENG_CPUEXP_KERNEL(iq2_xs_avx512) {
    alignas(64) uint16_t pick[4][32];
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 32; ++i) pick[p][i] = static_cast<uint16_t>(4 * p + i / 8);
    iq2_rows<74>(w, rows, x, batch, y, [&](const uint8_t* p, __m512i* grid, uint64_t* minus, __m512i* m16) {
        const __m512i q = _mm512_loadu_si512(p + 2);
        const __m512i index = _mm512_and_si512(q, _mm512_set1_epi16(511));
        const __m512i i0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(index));
        const __m512i i1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(index, 1));
        grid[0] = _mm512_i32gather_epi64(_mm512_castsi512_si256(i0), quant::iq2xs_grid, 8);
        grid[1] = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(i0, 1), quant::iq2xs_grid, 8);
        grid[2] = _mm512_i32gather_epi64(_mm512_castsi512_si256(i1), quant::iq2xs_grid, 8);
        grid[3] = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(i1, 1), quant::iq2xs_grid, 8);
        complete_signs(_mm512_cvtepi16_epi8(_mm512_srli_epi16(q, 9)), minus);
        const __m128i k = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 66));
        const __m128i n = _mm_and_si128(_mm_unpacklo_epi8(k, _mm_srli_epi16(k, 4)), _mm_set1_epi8(15));
        const __m512i m = _mm512_zextsi256_si512(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_add_epi8(n, n), _mm_set1_epi8(1))));
        for (int g = 0; g < 4; ++g) m16[g] = _mm512_permutexvar_epi16(_mm512_load_si512(pick[g]), m);
    });
}

ENG_CPUEXP_KERNEL(mxfp4_avx512) {
    const int64_t quads = x[0].n / 128;  // 4 weight blocks of 32, one activation group
    const __m512i table = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i zero = _mm512_setzero_si512(), minus = _mm512_set1_epi8(8);
    const __m512i nibble = _mm512_set1_epi8(15), ones = _mm512_set1_epi16(1);
    // From lanes lo0..lo3 and hi0..hi3 to lo0 hi0 lo1 hi1 and lo2 hi2 lo3 hi3.
    const __m512i first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), second = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    const __m512i own0 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i own1 = _mm512_add_epi32(own0, _mm512_set1_epi32(2));
    for (int64_t r = 0; r < rows; ++r) {
        __m512 acc[quant::kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        for (int64_t b = 0; b < quads; ++b, w += 68) {
            _mm_prefetch(reinterpret_cast<const char*>(w + 2048), _MM_HINT_T0);
            const __m128i e = _mm_setr_epi32(w[0], w[17], w[34], w[51]);
            const __m128 ws = _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32(e, 23)), _mm_set1_ps(0.5f));
            const auto part = [&](int i) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 17 * i + 1)); };
            __m512i c = _mm512_zextsi128_si512(part(0));
            c = _mm512_inserti32x4(c, part(1), 1);
            c = _mm512_inserti32x4(c, part(2), 2);
            c = _mm512_inserti32x4(c, part(3), 3);
            const __m512i lo = _mm512_and_si512(c, nibble);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), nibble);
            const __m512i c0 = _mm512_permutex2var_epi64(lo, first, hi), c1 = _mm512_permutex2var_epi64(lo, second, hi);
            const __m512i u0 = _mm512_shuffle_epi8(table, c0), u1 = _mm512_shuffle_epi8(table, c1);
            const __mmask64 m0 = _mm512_test_epi8_mask(c0, minus), m1 = _mm512_test_epi8_mask(c1, minus);
            const __m512 wide = _mm512_zextps128_ps512(ws);
            const __m512 s0 = _mm512_permutexvar_ps(own0, wide), s1 = _mm512_permutexvar_ps(own1, wide);
            for (int v = 0; v < batch; ++v) {
                const int8_t* a = x[v].a + 128 * b;
                const __m512i a0 = _mm512_load_si512(a), a1 = _mm512_load_si512(a + 64);
                const __m512i p0 = _mm512_madd_epi16(_mm512_maddubs_epi16(u0, _mm512_mask_sub_epi8(a0, m0, zero, a0)), ones);
                const __m512i p1 = _mm512_madd_epi16(_mm512_maddubs_epi16(u1, _mm512_mask_sub_epi8(a1, m1, zero, a1)), ones);
                const __m512 inner = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), s0, _mm512_mul_ps(_mm512_cvtepi32_ps(p1), s1));
                acc[v] = _mm512_fmadd_ps(inner, _mm512_set1_ps(x[v].scale[b]), acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(acc[v]);
    }
}

ENG_CPUEXP_KERNEL(iq1_s_ready_avx512) {
    const int64_t blocks = x[0].n / 256;
    const int64_t stride = iq1_s_ready_stride(blocks);
    __m512i at[4];
    for (int p = 0; p < 4; ++p) {
        alignas(64) uint16_t pick[32];
        for (int i = 0; i < 32; ++i) pick[i] = static_cast<uint16_t>(2 * p + i / 16);
        at[p] = _mm512_load_si512(pick);
    }
    const __m512i three = _mm512_set1_epi8(3);
    for (int64_t r = 0; r < rows; ++r, w += stride) {
        __m512 acc[quant::kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        const uint8_t* meta = w + 64 * blocks;
        for (int64_t b = 0; b < blocks; ++b, meta += 10) {
            // Without this, two thirds of the time goes to waiting for memory.
            _mm_prefetch(reinterpret_cast<const char*>(w + 64 * b + 1536), _MM_HINT_T0);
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
                const int8_t* a = x[v].a + 256 * b;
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

}  // namespace eng::cpuexp::detail
