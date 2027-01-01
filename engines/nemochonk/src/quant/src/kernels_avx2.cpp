// AVX2 kernels. Built with /arch:AVX2; only called after a CPUID check.
//
// All kernels decode a block of weights once, then apply it to each vector of the batch.
//
// Q1_0: for each weight take 128 + a (bit 1) or 128 - a (bit 0). SAD against zero adds up these
//   unsigned bytes; the total exceeds the wanted sum of +-a by 128 per weight whatever the bits
//   are, and is subtracted as an integer.
//
// IQ1: codebook entries are used as g + 1 in {0,1,2}, unsigned as maddubs wants. With m = 2k+1:
//   sum m (g + shift) a = sum m (g + 1) a - m (1 - shift) sum a,   1 - shift = 7/8 or 9/8.
//   Largest 16-bit pair sum: 2 * 2 * 127. m is applied by the 16 -> 32 bit madd.
#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace eng::quant::detail {
namespace {

float sum_lanes(__m256 v) {
    const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 d = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_movehdup_ps(d)));
}

uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

__m256 broadcast_half(uint16_t h) { return _mm256_cvtph_ps(_mm_set1_epi16(static_cast<short>(h))); }

uint16_t load16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// Eight codebook entries. lo: the low 8 bits of each index; high: the other 3 bits at bits 8..10
// of each lane, among other bits that are masked off here.
void grid_x8(const uint8_t* lo, __m256i high, __m256i* grid) {
    const __m256i low = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo)));
    const __m256i idx = _mm256_or_si256(_mm256_and_si256(high, _mm256_set1_epi32(0x700)), low);
    const long long* table = reinterpret_cast<const long long*>(iq1_grid_plus1);
    grid[0] = _mm256_i32gather_epi64(table, _mm256_castsi256_si128(idx), 8);
    grid[1] = _mm256_i32gather_epi64(table, _mm256_extracti128_si256(idx, 1), 8);
}

const __m256i* ptr(const void* p) { return static_cast<const __m256i*>(p); }

}  // namespace

void quantize_groups_avx2(const float* x, int64_t groups, int8_t* a, uint8_t* neg, float* scale, float* sum32,
                          float* sum8) {
    const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i c128 = _mm256_set1_epi8(-128);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t g = 0; g < groups; ++g) {
        __m256 top = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) top = _mm256_max_ps(top, _mm256_and_ps(magnitude, _mm256_loadu_ps(x + i)));
        __m128 q = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
        q = _mm_max_ps(q, _mm_movehl_ps(q, q));
        const float peak = _mm_cvtss_f32(_mm_max_ss(q, _mm_movehdup_ps(q)));
        const float s = peak / 127.0f;
        const __m256 inv = _mm256_set1_ps(s > 0.0f ? 127.0f / peak : 0.0f);
        const __m256 vs = _mm256_set1_ps(s);
        *scale++ = s;
        for (int half = 0; half < 2; ++half) {
            // Sums of 8 bytes: SAD of a + 128, minus 8 * 128.
            __m256i sums[2];
            for (int h = 0; h < 2; ++h, x += 32, a += 32, neg += 32) {
                const auto cvt = [&](int i) {
                    return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
                };
                const __m256i lo = _mm256_packs_epi32(cvt(0), cvt(8));
                const __m256i hi = _mm256_packs_epi32(cvt(16), cvt(24));
                __m256i v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), order);
                v = _mm256_max_epi8(v, _mm256_set1_epi8(-127));
                _mm256_store_si256(reinterpret_cast<__m256i*>(a), v);
                _mm256_store_si256(reinterpret_cast<__m256i*>(neg), _mm256_sub_epi8(c128, v));
                sums[h] = _mm256_sad_epu8(_mm256_xor_si256(v, c128), _mm256_setzero_si256());
            }
            // Eight 64-bit sums -> eight 32-bit sums in order.
            const __m256i mixed = _mm256_castps_si256(
                _mm256_shuffle_ps(_mm256_castsi256_ps(sums[0]), _mm256_castsi256_ps(sums[1]), 0x88));
            const __m256i t8 = _mm256_sub_epi32(_mm256_permute4x64_epi64(mixed, 0xd8), _mm256_set1_epi32(1024));
            _mm256_store_ps(sum8, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(t8)));
            const __m128i t4 = _mm_hadd_epi32(_mm256_castsi256_si128(t8), _mm256_extracti128_si256(t8, 1));
            _mm_storel_pi(reinterpret_cast<__m64*>(sum32),
                          _mm_mul_ps(_mm256_castps256_ps128(vs), _mm_cvtepi32_ps(_mm_hadd_epi32(t4, t4))));
            sum8 += 8;
            sum32 += 2;
        }
    }
}

ENG_QUANT_KERNEL(q1_0_avx2) {
    const int64_t blocks = x[0].n / 128;
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i zero = _mm256_setzero_si256();
    for (int64_t r = 0; r < rows; ++r) {
        __m256 acc[kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm256_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += 18) {
            __m256i set[4];
            for (int g = 0; g < 4; ++g) {
                int word;
                std::memcpy(&word, w + 2 + 4 * g, 4);
                set[g] = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(word), spread), bits), bits);
            }
            const __m256 d = broadcast_half(load16(w));
            for (int v = 0; v < batch; ++v) {
                const uint8_t* neg = x[v].neg + 128 * b;
                // Modulo 256, -(128 - a) = 128 + a; (t ^ m) - m negates where m = -1.
                const auto sad = [&](int g) {
                    const __m256i t = _mm256_xor_si256(_mm256_load_si256(ptr(neg + 32 * g)), set[g]);
                    return _mm256_sad_epu8(_mm256_sub_epi8(t, set[g]), zero);
                };
                const __m256i s = _mm256_add_epi32(_mm256_add_epi32(sad(0), sad(1)), _mm256_add_epi32(sad(2), sad(3)));
                const __m256i exact = _mm256_sub_epi32(s, _mm256_set1_epi64x(128 * 128 / 4));
                const __m256 inner = _mm256_mul_ps(_mm256_cvtepi32_ps(exact), _mm256_broadcast_ss(x[v].scale + b));
                acc[v] = _mm256_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = sum_lanes(acc[v]);
    }
}

ENG_QUANT_KERNEL(iq1_s_avx2) {
    const int64_t blocks = x[0].n / 256;
    for (int64_t r = 0; r < rows; ++r) {
        __m256 acc[kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm256_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += 50) {
            const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 34));
            const __m128i m8 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h8, 11), _mm_set1_epi16(14)),
                                            _mm_set1_epi16(1));
            const __m256 minus = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16));
            const __m256 offset = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(m8)),
                _mm256_blendv_ps(_mm256_set1_ps(-0.875f), _mm256_set1_ps(-1.125f), minus));
            alignas(16) uint16_t m[8];
            _mm_store_si128(reinterpret_cast<__m128i*>(m), m8);
            __m256i grid[8];
            const __m256i h32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 8);
            for (int q = 0; q < 4; ++q) {
                // Two h, four indices each: 3-bit fields 0..3 go to bits 8..10.
                const __m256i pair = _mm256_permutevar8x32_epi32(
                    h32, _mm256_add_epi32(_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_set1_epi32(2 * q)));
                grid_x8(w + 2 + 8 * q, _mm256_srlv_epi32(pair, _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9)),
                        grid + 2 * q);
            }
            const __m256 d = broadcast_half(load16(w));
            for (int v = 0; v < batch; ++v) {
                __m256 inner = _mm256_mul_ps(offset, _mm256_load_ps(x[v].sum32 + 8 * b));
                for (int h = 0; h < 2; ++h) {
                    __m256i s = _mm256_setzero_si256();
                    for (int g = 4 * h; g < 4 * h + 4; ++g) {
                        const __m256i a = _mm256_load_si256(ptr(x[v].a + 256 * b + 32 * g));
                        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(grid[g], a),
                                                                  _mm256_set1_epi16(static_cast<short>(m[g]))));
                    }
                    inner = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_broadcast_ss(x[v].scale + 2 * b + h), inner);
                }
                acc[v] = _mm256_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = sum_lanes(acc[v]);
    }
}

ENG_QUANT_KERNEL(iq1_m_avx2) {
    const int64_t blocks = x[0].n / 256;
    // Bytes 2i, 2i+1 of the byte-wise m table widened to eight 16-bit lanes each.
    const __m256i widen = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                                           1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
    for (int64_t r = 0; r < rows; ++r) {
        __m256 acc[kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm256_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += 56) {
            const uint64_t s = load64(w + 48);
            const uint64_t k48 = _pext_u64(s, 0x0fff0fff0fff0fffull);
            alignas(16) uint64_t m[2] = {_pdep_u64(k48, 0x0e0e0e0e0e0e0e0eull) | 0x0101010101010101ull,
                                         _pdep_u64(k48 >> 24, 0x0e0e0e0e0e0e0e0eull) | 0x0101010101010101ull};
            const uint8_t* m_bytes = reinterpret_cast<const uint8_t*>(m);
            __m256i grid[8], m16[8];
            __m256 offset[4];
            for (int g = 0; g < 8; ++g)
                m16[g] = _mm256_shuffle_epi8(_mm256_set1_epi16(static_cast<short>(load16(m_bytes + 2 * g))), widen);
            for (int q = 0; q < 4; ++q) {
                // Eight groups of 8 elements: m of each pair, shift sign = bit 3 of each nibble.
                uint32_t nibbles, mq;
                std::memcpy(&nibbles, w + 32 + 4 * q, 4);
                std::memcpy(&mq, m_bytes + 4 * q, 4);
                // Shift counts of 32 give 0: nibble i goes to bits 8..11, moving left or right.
                const __m256i all = _mm256_set1_epi32(static_cast<int>(nibbles));
                grid_x8(w + 8 * q,
                        _mm256_or_si256(_mm256_sllv_epi32(all, _mm256_setr_epi32(8, 4, 0, 32, 32, 32, 32, 32)),
                                        _mm256_srlv_epi32(all, _mm256_setr_epi32(32, 32, 32, 4, 8, 12, 16, 20))),
                        grid + 2 * q);
                const __m256i twice = _mm256_cvtepu8_epi32(
                    _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(mq)),
                                     _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, -1, -1, -1, -1, -1, -1, -1, -1)));
                const __m256i top = _mm256_sllv_epi32(all, _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0));
                offset[q] = _mm256_mul_ps(_mm256_cvtepi32_ps(twice),
                                          _mm256_blendv_ps(_mm256_set1_ps(-0.875f), _mm256_set1_ps(-1.125f),
                                                           _mm256_castsi256_ps(top)));
            }
            const __m256 d = broadcast_half(static_cast<uint16_t>(_pext_u64(s, 0xf000f000f000f000ull)));
            for (int v = 0; v < batch; ++v) {
                __m256 inner = _mm256_setzero_ps();
                for (int q = 0; q < 4; ++q)
                    inner = _mm256_fmadd_ps(offset[q], _mm256_load_ps(x[v].sum8 + 32 * b + 8 * q), inner);
                for (int h = 0; h < 2; ++h) {
                    __m256i sum = _mm256_setzero_si256();
                    for (int g = 4 * h; g < 4 * h + 4; ++g) {
                        const __m256i a = _mm256_load_si256(ptr(x[v].a + 256 * b + 32 * g));
                        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(grid[g], a), m16[g]));
                    }
                    inner = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_broadcast_ss(x[v].scale + 2 * b + h), inner);
                }
                acc[v] = _mm256_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = sum_lanes(acc[v]);
    }
}

}  // namespace eng::quant::detail
