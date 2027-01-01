// AVX-512 F/BW/VL/DQ kernels, no VNNI. Built with /arch:AVX512; only called after a CPUID check.
// The arithmetic is explained in kernels_avx2.cpp.
#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace eng::quant::detail {
namespace {

uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// The binary16 scales that start `blocks` consecutive blocks, as floats. Reads the first 4 bytes
// of each block.
void block_scales(const uint8_t* w, int stride, int64_t blocks, float* out) {
    const __m512i at = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                          _mm512_set1_epi32(stride));
    for (int64_t b = 0; b < blocks; b += 16) {
        const int64_t left = blocks - b;
        const __mmask16 m = static_cast<__mmask16>(left >= 16 ? 0xffff : (1 << left) - 1);
        const __m512i h = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m, at, w + b * stride, 1);
        _mm512_mask_storeu_ps(out + b, m, _mm512_cvtph_ps(_mm512_cvtepi32_epi16(h)));
    }
}

// 16 codebook entries. lo: the low 8 bits of each index; high: the other 3 bits already moved to
// bits 8..10 of each lane, among other bits that are masked off here.
// On this Skylake-W (microcode 0x02006B06) gathers beat eight separate loads by about 2.5x.
// Microcode with the "Downfall" mitigation slows them down: measure again after a BIOS update.
void grid_x16(const uint8_t* lo, __m512i high, __m512i* grid) {
    const __m512i low = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo)));
    const __m512i idx = _mm512_ternarylogic_epi32(high, _mm512_set1_epi32(0x700), low, 0xea);  // (a & b) | c
    grid[0] = _mm512_i32gather_epi64(_mm512_castsi512_si256(idx), iq1_grid_plus1, 8);
    grid[1] = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(idx, 1), iq1_grid_plus1, 8);
}

// scale * sum of (g + 1) * a * m over 128 elements, spread over 16 lanes, added to acc.
__m512 add128(__m512 acc, const __m512i* grid, const __m512i* m16, const int8_t* a, float scale) {
    const __m512i s0 = _mm512_madd_epi16(_mm512_maddubs_epi16(grid[0], _mm512_load_si512(a)), m16[0]);
    const __m512i s1 = _mm512_madd_epi16(_mm512_maddubs_epi16(grid[1], _mm512_load_si512(a + 64)), m16[1]);
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(s0, s1)), _mm512_set1_ps(scale), acc);
}

constexpr int64_t kMaxBlocks = 64;  // scales converted at a time

}  // namespace

void build_lut_avx512(const int8_t* a, int64_t n, uint8_t* lut) {
    // twice, lane c: byte i is 2 if bit i of c is set, else 0. t = 508 - sum a + 2 * sum of the set a.
    alignas(64) uint8_t bytes[64];
    for (int i = 0; i < 64; ++i) bytes[i] = static_cast<uint8_t>(((i / 4) >> (i % 4)) & 1 ? 2 : 0);
    const __m512i twice = _mm512_load_si512(bytes);
    const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
    for (int64_t k = 0; k < n; k += 64) {
        alignas(64) int base[16];
        const __m512i sums = _mm512_madd_epi16(_mm512_maddubs_epi16(ones8, _mm512_load_si512(a + k)), ones16);
        _mm512_store_si512(base, _mm512_sub_epi32(_mm512_set1_epi32(508), sums));
        for (int i = 0; i < 16; ++i, lut += 32) {
            int four;
            std::memcpy(&four, a + k + 4 * i, 4);
            const __m512i set = _mm512_madd_epi16(_mm512_maddubs_epi16(twice, _mm512_set1_epi32(four)), ones16);
            const __m512i t = _mm512_add_epi32(set, _mm512_set1_epi32(base[i]));
            _mm_store_si128(reinterpret_cast<__m128i*>(lut),
                            _mm512_cvtepi32_epi8(_mm512_and_si512(t, _mm512_set1_epi32(31))));
            _mm_store_si128(reinterpret_cast<__m128i*>(lut + 16), _mm512_cvtepi32_epi8(_mm512_srli_epi32(t, 5)));
        }
    }
}

namespace {

constexpr int kTile = 64;       // rows per tile
constexpr int kTileBlocks = 8;  // blocks transposed at a time: 144 bytes per row

// Transposes 16 bytes of each of 64 rows: byte r of out[c] = byte c of row r.
void transpose_64x16(const uint8_t* w, int64_t stride, __m512i* out) {
    __m512i a[16], b[16];
    for (int i = 0; i < 16; ++i) {
        const auto row = [&](int lane) {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + (i + 16 * lane) * stride));
        };
        __m512i v = _mm512_zextsi128_si512(row(0));
        v = _mm512_inserti32x4(v, row(1), 1);
        v = _mm512_inserti32x4(v, row(2), 2);
        a[i] = _mm512_inserti32x4(v, row(3), 3);
    }
    // Four perfect shuffles of the 16 registers.
    for (int i = 0; i < 8; ++i) {
        b[2 * i] = _mm512_unpacklo_epi8(a[i], a[i + 8]);
        b[2 * i + 1] = _mm512_unpackhi_epi8(a[i], a[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        a[2 * i] = _mm512_unpacklo_epi8(b[i], b[i + 8]);
        a[2 * i + 1] = _mm512_unpackhi_epi8(b[i], b[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        b[2 * i] = _mm512_unpacklo_epi8(a[i], a[i + 8]);
        b[2 * i + 1] = _mm512_unpackhi_epi8(a[i], a[i + 8]);
    }
    for (int i = 0; i < 8; ++i) {
        _mm512_store_si512(out + 2 * i, _mm512_unpacklo_epi8(b[i], b[i + 8]));
        _mm512_store_si512(out + 2 * i + 1, _mm512_unpackhi_epi8(b[i], b[i + 8]));
    }
}

// 64 rows at once. A weight byte is two 4-bit codes; the sum of +-a over 4 columns comes from a
// 16-entry table of the activation, read by one shuffle for 64 rows. The table value t (0..1016)
// is split in two 5-bit halves so that 8 of them add up in 8 bits; a block of 128 columns is 32
// table reads, at most 32512 in 16 bits, and exceeds the wanted sum by 32 * 508.
// Rows are kept in four vectors: q holds rows q, q + 4, q + 8, ...
template <bool kSingle>  // batch == 1: the codes are used once, so they are not stored
void q1_0_tile(const uint8_t* w, int64_t stride, int64_t blocks, const ActivationView* x, int batch,
               float* const* y, int64_t row0, bool more) {
    const __m512i nibble = _mm512_set1_epi8(15);
    const char* ahead = reinterpret_cast<const char*>(w + kTile * stride);
    __m512 acc[kMaxBatch][4];
    for (int v = 0; v < batch; ++v)
        for (__m512& q : acc[v]) q = _mm512_setzero_ps();
    for (int64_t first = 0; first < blocks; first += kTileBlocks) {
        const int count = static_cast<int>(blocks - first < kTileBlocks ? blocks - first : kTileBlocks);
        const int bytes = 18 * count;
        __m512i column[18 * kTileBlocks];
        // The last step may overlap the previous one, so as not to read past the row.
        for (int c = 0; c < bytes; c += 16) {
            const int at = c + 16 <= bytes ? c : bytes - 16;
            transpose_64x16(w + 18 * first + at, stride, column + at);
        }
        for (int b = 0; b < count; ++b) {
            // Tiles are read across rows, which defeats the hardware prefetcher. Meanwhile the
            // next tile is fetched to L2 in address order, 18 cache lines per block of this one.
            if (more)
                for (int i = 0; i < 18; ++i, ahead += 64) _mm_prefetch(ahead, _MM_HINT_T1);
            const __m512i* col = column + 18 * b;
            // Block scales: 16-bit lanes of rows 0,2,4.. and 1,3,5.., then every fourth row.
            const __m512i low = _mm512_set1_epi16(0xff);
            const __m512i even = _mm512_ternarylogic_epi32(low, col[0], _mm512_slli_epi16(col[1], 8), 0xca);
            const __m512i odd = _mm512_ternarylogic_epi32(low, _mm512_srli_epi16(col[0], 8), col[1], 0xca);
            const __m512 d[4] = {_mm512_cvtph_ps(_mm512_cvtepi32_epi16(even)),
                                 _mm512_cvtph_ps(_mm512_cvtepi32_epi16(odd)),
                                 _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(even, 16))),
                                 _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(odd, 16)))};
            __m512i code[32];
            if constexpr (!kSingle)
                for (int c = 0; c < 16; ++c) {
                    _mm512_store_si512(code + 2 * c, _mm512_and_si512(col[2 + c], nibble));
                    _mm512_store_si512(code + 2 * c + 1, _mm512_and_si512(_mm512_srli_epi16(col[2 + c], 4), nibble));
                }
            for (int v = 0; v < batch; ++v) {
                const uint8_t* lut = x[v].lut + 1024 * (first + b);
                // all = even byte + 256 * odd byte (mod 2^16); odds = odd byte.
                __m512i lo_all = _mm512_setzero_si512(), lo_odd = lo_all, hi_all = lo_all, hi_odd = lo_all;
                for (int part = 0; part < 4; ++part, lut += 256) {
                    __m512i lo = _mm512_setzero_si512(), hi = lo;
                    const auto look = [&](int i, __m512i c) {
                        const __m128i* t = reinterpret_cast<const __m128i*>(lut + 32 * i);
                        lo = _mm512_add_epi8(lo, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(t)), c));
                        hi = _mm512_add_epi8(hi, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_load_si128(t + 1)), c));
                    };
                    const auto byte = [&](int i) {
                        if constexpr (kSingle) {
                            const __m512i c = col[2 + 4 * part + i];
                            look(2 * i, _mm512_and_si512(c, nibble));
                            look(2 * i + 1, _mm512_and_si512(_mm512_srli_epi16(c, 4), nibble));
                        } else {
                            look(2 * i, code[8 * part + 2 * i]);
                            look(2 * i + 1, code[8 * part + 2 * i + 1]);
                        }
                    };
                    byte(0);
                    byte(1);
                    byte(2);
                    byte(3);
                    lo_all = _mm512_add_epi16(lo_all, lo);
                    hi_all = _mm512_add_epi16(hi_all, hi);
                    lo_odd = _mm512_add_epi16(lo_odd, _mm512_srli_epi16(lo, 8));
                    hi_odd = _mm512_add_epi16(hi_odd, _mm512_srli_epi16(hi, 8));
                }
                const __m512i lo_even = _mm512_sub_epi16(lo_all, _mm512_slli_epi16(lo_odd, 8));
                const __m512i hi_even = _mm512_sub_epi16(hi_all, _mm512_slli_epi16(hi_odd, 8));
                const __m512i excess = _mm512_set1_epi16(32 * 508);
                const __m512i s_even =
                    _mm512_sub_epi16(_mm512_add_epi16(lo_even, _mm512_slli_epi16(hi_even, 5)), excess);
                const __m512i s_odd = _mm512_sub_epi16(_mm512_add_epi16(lo_odd, _mm512_slli_epi16(hi_odd, 5)), excess);
                const __m512i s[4] = {_mm512_srai_epi32(_mm512_slli_epi32(s_even, 16), 16),
                                      _mm512_srai_epi32(_mm512_slli_epi32(s_odd, 16), 16),
                                      _mm512_srai_epi32(s_even, 16), _mm512_srai_epi32(s_odd, 16)};
                const __m512 scale = _mm512_set1_ps(x[v].scale[first + b]);
                for (int q = 0; q < 4; ++q)
                    acc[v][q] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(s[q]), scale), d[q], acc[v][q]);
            }
        }
    }
    for (int v = 0; v < batch; ++v) {
        alignas(64) float out[4][16];
        for (int q = 0; q < 4; ++q) _mm512_store_ps(out[q], acc[v][q]);
        for (int r = 0; r < kTile; ++r) y[v][row0 + r] = out[r % 4][r / 4];
    }
}

// Row by row, for rows that do not fill a tile. Each vector gets its own sweep over the row (720
// bytes at most for our matrices, in L1 after the first sweep) with the sum in a register.
void q1_0_row(const uint8_t* w, int64_t blocks, const ActivationView* x, int batch, float* const* y, int64_t r) {
    const __m512i zero = _mm512_setzero_si512();
    __m512 total[kMaxBatch];
    for (int v = 0; v < batch; ++v) total[v] = _mm512_setzero_ps();
    for (int64_t first = 0; first < blocks; first += kMaxBlocks) {
        const int64_t count = blocks - first < kMaxBlocks ? blocks - first : kMaxBlocks;
        alignas(64) float d[kMaxBlocks];
        block_scales(w + 18 * first, 18, count, d);
        for (int v = 0; v < batch; ++v) {
            const uint8_t* p = w + 18 * first + 2;
            const uint8_t* neg = x[v].neg + 128 * first;
            const float* scale = x[v].scale + first;
            __m512 acc = total[v];
            for (int64_t b = 0; b < count; ++b, p += 18, neg += 128) {
                const __m512i n0 = _mm512_load_si512(neg);
                const __m512i n1 = _mm512_load_si512(neg + 64);
                // Modulo 256, 0 - (128 - a) = 128 + a.
                const __m512i s0 = _mm512_sad_epu8(_mm512_mask_sub_epi8(n0, load64(p), zero, n0), zero);
                const __m512i s1 = _mm512_sad_epu8(_mm512_mask_sub_epi8(n1, load64(p + 8), zero, n1), zero);
                const __m512i s = _mm512_sub_epi32(_mm512_add_epi32(s0, s1), _mm512_set1_epi64(128 * 128 / 8));
                const __m512 inner = _mm512_mul_ps(_mm512_cvtepi32_ps(s), _mm512_set1_ps(scale[b]));
                acc = _mm512_fmadd_ps(inner, _mm512_set1_ps(d[b]), acc);
            }
            total[v] = acc;
        }
    }
    for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(total[v]);
}

}  // namespace

ENG_QUANT_KERNEL(q1_0_avx512) {
    const int64_t blocks = x[0].n / 128;
    const int64_t stride = 18 * blocks;
    bool tables = true;
    for (int v = 0; v < batch; ++v) tables = tables && x[v].lut != nullptr;
    int64_t r = 0;
    // The first tile has not been fetched by a previous one.
    if (tables && rows >= kTile)
        for (int64_t i = 0; i < kTile * stride; i += 64)
            _mm_prefetch(reinterpret_cast<const char*>(w + i), _MM_HINT_T1);
    if (tables)
        for (; r + kTile <= rows; r += kTile)
            (batch == 1 ? q1_0_tile<true> : q1_0_tile<false>)(w + r * stride, stride, blocks, x, batch, y, r,
                                                              r + 2 * kTile <= rows);
    for (; r < rows; ++r) q1_0_row(w + r * stride, blocks, x, batch, y, r);
}

ENG_QUANT_KERNEL(iq1_s_avx512) {
    const int64_t blocks = x[0].n / 256;
    // For 64 elements: the 16-bit m of two groups of 32, each copied to 16 lanes.
    alignas(64) uint16_t pick[4][32];
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 32; ++i) pick[p][i] = static_cast<uint16_t>(2 * p + i / 16);
    // Each h serves four indices; its 3-bit fields 0..3 are rotated to bits 8..10.
    const __m512i four0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i four1 = _mm512_add_epi32(four0, _mm512_set1_epi32(4));
    const __m512i rot = _mm512_broadcast_i32x4(_mm_setr_epi32(8, 5, 2, 31));
    for (int64_t r = 0; r < rows; ++r) {
        __m512 acc[kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += 50) {
            const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 34));
            const __m128i m8 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h8, 11), _mm_set1_epi16(14)),
                                            _mm_set1_epi16(1));
            const __m256 offset = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(m8)),
                _mm256_mask_blend_ps(_mm_movepi16_mask(h8), _mm256_set1_ps(-0.875f), _mm256_set1_ps(-1.125f)));
            // zext, not cast: MSVC 14.44 implements the cast by a round trip through memory, which
            // stalls on store forwarding (measured: +10 cycles per 64 weights).
            const __m512i h32 = _mm512_zextsi256_si512(_mm256_cvtepu16_epi32(h8));
            __m512i grid[4], m16[4];
            grid_x16(w + 2, _mm512_rolv_epi32(_mm512_permutexvar_epi32(four0, h32), rot), grid);
            grid_x16(w + 18, _mm512_rolv_epi32(_mm512_permutexvar_epi32(four1, h32), rot), grid + 2);
            for (int p = 0; p < 4; ++p)
                m16[p] = _mm512_permutexvar_epi16(_mm512_load_si512(pick[p]), _mm512_zextsi128_si512(m8));
            const __m512 d = _mm512_cvtph_ps(_mm256_broadcastw_epi16(_mm_loadu_si16(w)));
            for (int v = 0; v < batch; ++v) {
                const int8_t* a = x[v].a + 256 * b;
                const float* s = x[v].scale + 2 * b;
                __m512 inner = _mm512_zextps256_ps512(_mm256_mul_ps(offset, _mm256_load_ps(x[v].sum32 + 8 * b)));
                inner = add128(inner, grid, m16, a, s[0]);
                inner = add128(inner, grid + 2, m16 + 2, a + 128, s[1]);
                acc[v] = _mm512_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(acc[v]);
    }
}

ENG_QUANT_KERNEL(iq1_m_avx512) {
    const int64_t blocks = x[0].n / 256;
    // For 64 elements: the byte m of four groups of 16, each widened to eight 16-bit lanes.
    alignas(64) uint8_t pick[4][64];
    for (int p = 0; p < 4; ++p)
        for (int i = 0; i < 64; ++i) pick[p][i] = static_cast<uint8_t>(i % 2 ? 0x80 : 4 * p + i / 16);
    // 32 bits hold eight nibbles; the low 3 bits of nibble i are rotated to bits 8..10.
    const __m512i eight = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i rot = _mm512_setr_epi32(8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12);
    const __m512i sign_bit = _mm512_setr_epi32(1 << 3, 1 << 7, 1 << 11, 1 << 15, 1 << 19, 1 << 23, 1 << 27,
                                               static_cast<int>(1u << 31), 1 << 3, 1 << 7, 1 << 11, 1 << 15, 1 << 19,
                                               1 << 23, 1 << 27, static_cast<int>(1u << 31));
    for (int64_t r = 0; r < rows; ++r) {
        __m512 acc[kMaxBatch];
        for (int v = 0; v < batch; ++v) acc[v] = _mm512_setzero_ps();
        for (int64_t b = 0; b < blocks; ++b, w += 56) {
            const uint64_t s = load64(w + 48);
            const uint64_t k48 = _pext_u64(s, 0x0fff0fff0fff0fffull);
            const __m128i m8 = _mm_set_epi64x(
                static_cast<long long>(_pdep_u64(k48 >> 24, 0x0e0e0e0e0e0e0e0eull) | 0x0101010101010101ull),
                static_cast<long long>(_pdep_u64(k48, 0x0e0e0e0e0e0e0e0eull) | 0x0101010101010101ull));
            const __m512i m128x4 = _mm512_broadcast_i32x4(m8);
            __m512i grid[4], m16[4];
            __m512 offset[2];
            for (int h = 0; h < 2; ++h) {
                const __m512i nibbles = _mm512_permutexvar_epi32(
                    eight, _mm512_zextsi128_si512(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 32 + 8 * h))));
                grid_x16(w + 16 * h, _mm512_rolv_epi32(nibbles, rot), grid + 2 * h);
                const __m128i twice = h ? _mm_unpackhi_epi8(m8, m8) : _mm_unpacklo_epi8(m8, m8);
                offset[h] = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(twice)),
                                          _mm512_mask_blend_ps(_mm512_test_epi32_mask(nibbles, sign_bit),
                                                               _mm512_set1_ps(-0.875f), _mm512_set1_ps(-1.125f)));
            }
            for (int p = 0; p < 4; ++p) m16[p] = _mm512_shuffle_epi8(m128x4, _mm512_load_si512(pick[p]));
            const __m512 d =
                _mm512_cvtph_ps(_mm256_set1_epi16(static_cast<short>(_pext_u64(s, 0xf000f000f000f000ull))));
            for (int v = 0; v < batch; ++v) {
                const int8_t* a = x[v].a + 256 * b;
                const float* sc = x[v].scale + 2 * b;
                __m512 inner = _mm512_mul_ps(offset[0], _mm512_load_ps(x[v].sum8 + 32 * b));
                inner = _mm512_fmadd_ps(offset[1], _mm512_load_ps(x[v].sum8 + 32 * b + 16), inner);
                inner = add128(inner, grid, m16, a, sc[0]);
                inner = add128(inner, grid + 2, m16 + 2, a + 128, sc[1]);
                acc[v] = _mm512_fmadd_ps(inner, d, acc[v]);
            }
        }
        for (int v = 0; v < batch; ++v) y[v][r] = _mm512_reduce_add_ps(acc[v]);
    }
}

}  // namespace eng::quant::detail
