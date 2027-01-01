#include "block.h"

#include <immintrin.h>

#include <algorithm>
#include <type_traits>

#include "columns.h"

namespace eng::nemo::block {
namespace {
constexpr std::int64_t kIn = 768, kHidden = 4096, kRow = kIn / 32 * 17, kBlock = kIn * 17, kColumn = kIn / 2;
constexpr int kAtOnce = 32;                                // positions of a pass over an expert

__m512 values() { return _mm512_setr_ps(0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -.5f, -1, -1.5f, -2, -3, -4, -6); }

void decode_row(const std::uint8_t* w, float* to) {
    const __m512 table = values();
    const __m128i low = _mm_set1_epi8(15);
    for (std::int64_t b = 0; b < kIn / 32; ++b, w += 17, to += 32) {
        const __m512 s = _mm512_castsi512_ps(_mm512_set1_epi32(w[0] << 23));
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
        _mm512_store_ps(to, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c, low)), table)));
        _mm512_store_ps(to + 16, _mm512_mul_ps(s, _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c, 4), low)), table)));
    }
}

template <int N>
void dots(const float* w, const float* const* x, float* const* h) {   // 4 rows by N positions
    __m512 a[N][4];
    for (auto& v : a) for (auto& r : v) r = _mm512_setzero_ps();
    for (std::int64_t i = 0; i < kIn; i += 16) {
        const __m512 w0 = _mm512_load_ps(w + i), w1 = _mm512_load_ps(w + kIn + i), w2 = _mm512_load_ps(w + 2 * kIn + i), w3 = _mm512_load_ps(w + 3 * kIn + i);
        for (int v = 0; v < N; ++v) {
            const __m512 e = _mm512_loadu_ps(x[v] + i);
            a[v][0] = _mm512_fmadd_ps(w0, e, a[v][0]), a[v][1] = _mm512_fmadd_ps(w1, e, a[v][1]);
            a[v][2] = _mm512_fmadd_ps(w2, e, a[v][2]), a[v][3] = _mm512_fmadd_ps(w3, e, a[v][3]);
        }
    }
    for (int v = 0; v < N; ++v) for (int r = 0; r < 4; ++r) h[v][r] = _mm512_reduce_add_ps(a[v][r]);
}

// (16 tanh(x / 16))^2 for x > 0, as in latent.cpp.
void activate(float* x, std::int64_t n) {
    const __m512 k = _mm512_set1_ps(1.0f / 16), top = _mm512_set1_ps(4.97f);
    for (std::int64_t i = 0; i < n; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        if (!_mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GT_OQ)) { _mm512_storeu_ps(x + i, _mm512_setzero_ps()); continue; }
        const __m512 t = _mm512_min_ps(_mm512_mul_ps(_mm512_max_ps(v, _mm512_setzero_ps()), k), top), s = _mm512_mul_ps(t, t);
        __m512 a = _mm512_add_ps(s, _mm512_set1_ps(378)), b = _mm512_fmadd_ps(s, _mm512_set1_ps(28), _mm512_set1_ps(3150));
        a = _mm512_fmadd_ps(a, s, _mm512_set1_ps(17325)), b = _mm512_fmadd_ps(b, s, _mm512_set1_ps(62370));
        a = _mm512_fmadd_ps(a, s, _mm512_set1_ps(135135)), b = _mm512_fmadd_ps(b, s, _mm512_set1_ps(135135));
        const __m512 y = _mm512_mul_ps(_mm512_set1_ps(16), _mm512_div_ps(_mm512_mul_ps(t, a), b));
        _mm512_storeu_ps(x + i, _mm512_mul_ps(y, y));
    }
}
}  // namespace

Expert::Expert() : h_(kAtOnce * kHidden + 16), y_(kAtOnce * kIn + 16) {}

void Expert::first(const std::uint8_t* up, const float* const* x, int count, float* h) {
    alignas(64) float w[4 * kIn];
    for (std::int64_t r = 0; r < kHidden; r += 4) {
        for (int i = 0; i < 4; ++i) {
            for (std::int64_t b = 0; b < kRow; b += 64) _mm_prefetch(reinterpret_cast<const char*>(up + (r + 8 + i) * kRow + b), _MM_HINT_T0);
            decode_row(up + (r + i) * kRow, w + i * kIn);
        }
        float* to[6];
        int v = 0;
        const auto some = [&](auto n) {
            constexpr int N = decltype(n)::value;
            for (int i = 0; i < N; ++i) to[i] = h + (v + i) * kHidden + r;
            dots<N>(w, x + v, to), v += N;
        };
        while (count - v >= 6) some(std::integral_constant<int, 6>{});
        switch (count - v) {
            case 5: some(std::integral_constant<int, 5>{}); break;
            case 4: some(std::integral_constant<int, 4>{}); break;
            case 3: some(std::integral_constant<int, 3>{}); break;
            case 2: some(std::integral_constant<int, 2>{}); break;
            case 1: some(std::integral_constant<int, 1>{}); break;
        }
    }
    activate(h, count * kHidden);
}

void Expert::second(const std::uint8_t* columns, const float* h, int count, float* y) {
    std::fill_n(y, count * kIn, 0.0f);
    const __m512 table = values();
    const __m128i low = _mm_set1_epi8(15);
    alignas(64) float w[32][kIn], scale[kIn];
    // In a column, byte i of a group of 32 holds rows i and i + 32 of 64; exponents have an order of their own.
    alignas(64) std::int16_t words[2][32];
    for (int k = 0; k < 64; ++k) { const int row = k % 32 / 8 * 16 + k % 8 + k / 32 * 8; words[row / 32][row % 32] = static_cast<std::int16_t>(k); }
    const auto exponents = [&](const std::uint8_t* e) {
        for (std::int64_t g = 0; g < kIn; g += 64) {
            const __m512i a = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + g))), b = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(e + g + 32)));
            for (int part = 0; part < 2; ++part) {
                const __m512i v = _mm512_permutex2var_epi16(a, _mm512_load_si512(words[part]), b);
                _mm512_store_ps(scale + g + 32 * part, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)), 23)));
                _mm512_store_ps(scale + g + 32 * part + 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v, 1)), 23)));
            }
        }
    };
    const auto decode = [&](const std::uint8_t* c, float* to) {
        for (std::int64_t g = 0; g < kIn; g += 64, c += 32)
            for (int half = 0; half < 2; ++half) {
                const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 16 * half));
                const auto put = [&](__m128i n, std::int64_t at) { _mm512_store_ps(to + at, _mm512_mul_ps(_mm512_load_ps(scale + at), _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(n), table))); };
                put(_mm_and_si128(v, low), g + 16 * half), put(_mm_and_si128(_mm_srli_epi16(v, 4), low), g + 32 + 16 * half);
            }
    };
    std::uint32_t used[kAtOnce], next[kAtOnce];
    const auto masks = [&](std::int64_t b, std::uint32_t* m) {
        std::uint32_t any = 0;
        for (int v = 0; v < count; ++v) {
            const float* a = h + v * kHidden + b * 32;
            m[v] = _mm512_cmp_ps_mask(_mm512_loadu_ps(a), _mm512_setzero_ps(), _CMP_NEQ_OQ) | static_cast<std::uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(a + 16), _mm512_setzero_ps(), _CMP_NEQ_OQ)) << 16;
            any |= m[v];
        }
        return any;
    };
    std::uint32_t any = masks(0, used);
    for (std::int64_t b = 0; b < kHidden / 32; ++b) {
        std::uint32_t later = 0;
        if (b + 1 < kHidden / 32) {
            later = masks(b + 1, next);
            const char* at = reinterpret_cast<const char*>(columns + (b + 1) * kBlock);
            if (later) for (std::int64_t i = 0; i < kIn; i += 64) _mm_prefetch(at + i, _MM_HINT_T0);
            for (std::uint32_t m = later; m; m &= m - 1)
                for (std::int64_t i = 0; i < kColumn; i += 64) _mm_prefetch(at + kIn + _tzcnt_u32(m) * kColumn + i, _MM_HINT_T0);
        }
        if (any) {
            const std::uint8_t* from = columns + b * kBlock;
            exponents(from);
            for (std::uint32_t m = any; m; m &= m - 1) { const auto i = _tzcnt_u32(m); decode(from + kIn + i * kColumn, w[i]); }
            for (int v = 0; v < count; ++v) {
                const float* a = h + v * kHidden + b * 32;
                float* o = y + v * kIn;
                for (std::uint32_t m = used[v]; m;) {      // up to six columns at once
                    const float* c[6];
                    __m512 f[6];
                    int n = 0;
                    for (; m && n < 6; m &= m - 1, ++n) { const auto i = _tzcnt_u32(m); c[n] = w[i], f[n] = _mm512_set1_ps(a[i]); }
                    for (std::int64_t i = 0; i < kIn; i += 32) {
                        __m512 s = _mm512_loadu_ps(o + i), t = _mm512_loadu_ps(o + i + 16);
                        for (int k = 0; k < n; ++k) s = _mm512_fmadd_ps(f[k], _mm512_load_ps(c[k] + i), s), t = _mm512_fmadd_ps(f[k], _mm512_load_ps(c[k] + i + 16), t);
                        _mm512_storeu_ps(o + i, s), _mm512_storeu_ps(o + i + 16, t);
                    }
                }
            }
        }
        any = later, std::copy_n(next, count, used);
    }
}

void Expert::run(const std::uint8_t* up, const std::uint8_t* columns, const Use* uses, int count) {
    for (int at = 0; at < count; at += kAtOnce) {
        const int n = std::min(kAtOnce, count - at);
        const float* x[kAtOnce];
        for (int v = 0; v < n; ++v) x[v] = uses[at + v].x;
        first(up, x, n, h_.data());
        second(columns, h_.data(), n, y_.data());
        for (int v = 0; v < n; ++v) {
            const __m512 w = _mm512_set1_ps(uses[at + v].weight);
            float* o = uses[at + v].sum;
            const float* y = &y_[static_cast<std::size_t>(v) * kIn];
            for (std::int64_t i = 0; i < kIn; i += 16) _mm512_storeu_ps(o + i, _mm512_fmadd_ps(w, _mm512_loadu_ps(y + i), _mm512_loadu_ps(o + i)));
        }
    }
}

}  // namespace eng::nemo::block
