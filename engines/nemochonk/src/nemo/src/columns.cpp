#include "columns.h"

#include <immintrin.h>

#include "quant/quant.h"

namespace eng::nemo::columns {
namespace {

constexpr std::int64_t kBlock = kRows * 17, kBlocks = kCols / 32, kColumn = kRows / 2, kGroups = kRows / kGroup;
constexpr std::int64_t kAhead = 2;                        // blocks fetched in advance

// Row of a group of 64 that comes out at place k: the registers interleave by lanes of 16 bytes.
constexpr std::int64_t row_at(std::int64_t k) { return k % 32 / 8 * 16 + k % 8 + k / 32 * 8; }

// 16 rows of 16 bytes, transposed.
void transpose(const __m128i* in, __m128i* out) {
    __m128i a[16], b[16];
    for (int i = 0; i < 16; ++i) a[i] = in[i];
    for (int step = 0; step < 4; ++step) {                // four perfect shuffles
        for (int i = 0; i < 8; ++i) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
        for (int i = 0; i < 16; ++i) a[i] = b[i];
    }
    for (int i = 0; i < 16; ++i) out[i] = a[i];
}

}  // namespace

bool supported() {
    int r[4];
    __cpuidex(r, 7, 0);
    return (r[1] >> 30 & 1) && (r[1] >> 16 & 1) && (_xgetbv(0) & 0xe6) == 0xe6;
}

void from_rows(const std::uint8_t* rows, std::uint8_t* columns) {
    const __m128i low = _mm_set1_epi8(15);
    for (std::int64_t b = 0; b < kBlocks; ++b) {
        std::uint8_t* to = columns + b * kBlock;
        for (std::int64_t g = 0; g < kGroups; ++g) {
            const std::uint8_t* from = rows + g * kGroup * kRowBytes + b * 17;
            for (std::int64_t k = 0; k < kGroup; ++k) to[g * kGroup + k] = from[row_at(k) * kRowBytes];
            for (std::int64_t h = 0; h < 2; ++h) {         // rows h * 16 .. and 32 + h * 16 ..
                __m128i first[16], second[16];
                for (std::int64_t i = 0; i < 16; ++i) {
                    first[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from + (h * 16 + i) * kRowBytes + 1));
                    second[i] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from + (32 + h * 16 + i) * kRowBytes + 1));
                }
                transpose(first, first), transpose(second, second);
                for (std::int64_t i = 0; i < 16; ++i) {    // columns i and i + 16
                    const __m128i a = _mm_or_si128(_mm_and_si128(first[i], low), _mm_slli_epi16(_mm_and_si128(second[i], low), 4));
                    const __m128i c = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(first[i], 4), low), _mm_andnot_si128(low, second[i]));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(to + kRows + i * kColumn + g * 32 + h * 16), a);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(to + kRows + (i + 16) * kColumn + g * 32 + h * 16), c);
                }
            }
        }
    }
}

void to_rows(const std::uint8_t* columns, std::int64_t g, std::uint8_t* rows) {
    const __m128i low = _mm_set1_epi8(15);
    for (std::int64_t b = 0; b < kBlocks; ++b) {
        const std::uint8_t* from = columns + b * kBlock;
        std::uint8_t* to = rows + b * 17;
        for (std::int64_t k = 0; k < kGroup; ++k) to[row_at(k) * kRowBytes] = from[g * kGroup + k];
        for (std::int64_t h = 0; h < 2; ++h) {
            __m128i first[16], second[16];
            for (std::int64_t i = 0; i < 16; ++i) {
                const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from + kRows + i * kColumn + g * 32 + h * 16));
                const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(from + kRows + (i + 16) * kColumn + g * 32 + h * 16));
                first[i] = _mm_or_si128(_mm_and_si128(a, low), _mm_slli_epi16(_mm_and_si128(c, low), 4));
                second[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), low), _mm_andnot_si128(low, c));
            }
            transpose(first, first), transpose(second, second);
            for (std::int64_t i = 0; i < 16; ++i) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + (h * 16 + i) * kRowBytes + 1), first[i]);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(to + (32 + h * 16 + i) * kRowBytes + 1), second[i]);
            }
        }
    }
}

void multiply(const std::uint8_t* columns, const quant::ActivationView& x, float* y) {
    // Doubled weights. A pair of columns adds 2 * 127 * 12 at most, so ten pairs fit in 16 bits.
    const __m512i table = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i nibble = _mm512_set1_epi8(15);
    alignas(64) float sum[kRows] = {};
    std::uint32_t masks[kBlocks + kAhead] = {};
    for (std::int64_t b = 0; b < kBlocks; ++b) masks[b] = _mm256_test_epi8_mask(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.a + 32 * b)), _mm256_set1_epi8(-1));
    const auto fetch = [&](std::int64_t b) {               // the processor does not guess which columns come next
        if (!masks[b]) return;
        const char* at = reinterpret_cast<const char*>(columns + b * kBlock);
        for (std::int64_t i = 0; i < kRows; i += 64) _mm_prefetch(at + i, _MM_HINT_T0);
        for (std::uint32_t m = masks[b]; m; m &= m - 1)
            for (std::int64_t i = 0; i < kColumn; i += 64) _mm_prefetch(at + kRows + _tzcnt_u32(m) * kColumn + i, _MM_HINT_T0);
    };
    for (std::int64_t b = 0; b < kAhead; ++b) fetch(b);
    for (std::int64_t b = 0; b < kBlocks; ++b) {
        fetch(b + kAhead);
        const std::int8_t* a = x.a + 32 * b;
        std::uint32_t used = masks[b];
        if (!used) continue;
        const std::uint8_t *exponents = columns + b * kBlock, *w = exponents + kRows;
        const __m512 scale = _mm512_set1_ps(0.5f * x.scale[b / 4]);
        while (used) {
            const std::uint8_t *p[10], *q[10];
            __m512i f[10];
            int n = 0;
            for (; used && n < 10; ++n) {
                const int i = static_cast<int>(_tzcnt_u32(used));
                used &= used - 1;
                const int j = used ? static_cast<int>(_tzcnt_u32(used)) : i;
                const int second = used ? a[j] : 0;
                used &= used - 1;
                p[n] = w + i * kColumn, q[n] = w + j * kColumn;
                f[n] = _mm512_set1_epi16(static_cast<short>(a[i] | second << 8));
            }
            for (std::int64_t g = 0; g < kGroups; ++g) {
                __m512i lo = _mm512_setzero_si512(), hi = lo;
                for (int k = 0; k < n; ++k) {
                    const auto weights = [&](const std::uint8_t* at) {
                        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at + g * 32));
                        return _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(v), _mm256_srli_epi16(v, 4), 1), nibble));
                    };
                    const __m512i u = weights(p[k]), v = weights(q[k]);
                    lo = _mm512_add_epi16(lo, _mm512_maddubs_epi16(f[k], _mm512_unpacklo_epi8(u, v)));
                    hi = _mm512_add_epi16(hi, _mm512_maddubs_epi16(f[k], _mm512_unpackhi_epi8(u, v)));
                }
                const auto add = [&](__m256i v, std::int64_t at) {
                    const __m512i e = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(exponents + at))), 23);
                    const __m512 s = _mm512_mul_ps(_mm512_castsi512_ps(e), scale);
                    _mm512_store_ps(sum + at, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v)), s, _mm512_load_ps(sum + at)));
                };
                add(_mm512_castsi512_si256(lo), g * 64), add(_mm512_extracti64x4_epi64(lo, 1), g * 64 + 16);
                add(_mm512_castsi512_si256(hi), g * 64 + 32), add(_mm512_extracti64x4_epi64(hi, 1), g * 64 + 48);
            }
        }
    }
    for (std::int64_t g = 0; g < kGroups; ++g)
        for (std::int64_t k = 0; k < kGroup; ++k) y[g * kGroup + row_at(k)] = sum[g * kGroup + k];
}

}  // namespace eng::nemo::columns
