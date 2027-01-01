#include "screen.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace eng::nemo {
namespace {
constexpr std::uint32_t kBlock = 34;                       // Q8_0: half scale, 32 bytes

float half(const std::uint8_t* p) {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v)));
}
float total(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
float length(const float* h, std::uint32_t n) {
    __m256 s = _mm256_setzero_ps();
    for (std::uint32_t i = 0; i < n; i += 8) { const __m256 v = _mm256_loadu_ps(h + i); s = _mm256_fmadd_ps(v, v, s); }
    return std::sqrt(total(s));
}
}  // namespace

Screen::Screen(const std::uint8_t* rows, std::uint32_t count, std::uint32_t cols, par::Pool& pool)
    : copy(std::size_t{count} * row_bytes(cols)), rows_(rows), count_(count), cols_(cols), lost_(count) {
    constexpr std::uint32_t part = 1024;
    pool.for_each((count + part - 1) / part, [&](std::int64_t t, int) {
        std::vector<float> w(cols);
        std::vector<std::uint8_t> code(cols);
        for (std::uint32_t r = static_cast<std::uint32_t>(t) * part; r < std::min(count, static_cast<std::uint32_t>(t + 1) * part); ++r) {
            const std::uint8_t* q = rows + std::size_t{r} * (cols / 32) * kBlock;
            double square = 0;
            for (std::uint32_t b = 0; b < cols / 32; ++b, q += kBlock) {
                const float s = half(q);
                for (std::uint32_t i = 0; i < 32; ++i) w[b * 32 + i] = s * static_cast<float>(static_cast<std::int8_t>(q[2 + i]));
            }
            for (float v : w) square += double{v} * v;
            float scale = static_cast<float>(std::sqrt(square / cols));
            double cross = 0, size = 0;
            for (int turn = 0; turn < 3; ++turn) {         // codes for a scale, then the best scale for these codes
                cross = size = 0;
                const float inverse = scale > 0 ? 1 / scale : 0;
                for (std::uint32_t i = 0; i < cols; ++i) {
                    code[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(w[i] * inverse + 2), 0, 3));
                    const double c = code[i] - 1.5;
                    cross += w[i] * c, size += c * c;
                }
                if (turn < 2) scale = static_cast<float>(cross / size);
            }
            lost_[r] = static_cast<float>(std::sqrt(std::max(0.0, square - 2 * scale * cross + scale * scale * size) / cols));
            std::uint8_t* to = &copy[std::size_t{r} * row_bytes(cols)];
            std::memset(to, 0, cols / 4);
            for (std::uint32_t i = 0; i < cols; ++i) {     // i = 64 g + 16 k + 4 s + b
                const std::uint32_t k = i % 64 / 16, s = i % 16 / 4, b = i % 4;
                to[i / 64 * 16 + 4 * k + b] |= static_cast<std::uint8_t>(code[i] << (2 * s));
            }
            std::memcpy(to + cols / 4, &scale, 4);
        }
    });
}

float Screen::exact(std::uint32_t token, const float* h) const {
    const std::uint8_t* q = rows_ + std::size_t{token} * (cols_ / 32) * kBlock;
    __m256 sum = _mm256_setzero_ps();
    for (std::uint32_t b = 0; b < cols_; b += 32, q += kBlock) {
        _mm_prefetch(reinterpret_cast<const char*>(q + 512), _MM_HINT_T0);
        __m256 s = _mm256_setzero_ps();
        for (std::uint32_t i = 0; i < 32; i += 8)
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 2 + i)))), _mm256_loadu_ps(h + b + i), s);
        sum = _mm256_fmadd_ps(s, _mm256_set1_ps(half(q)), sum);
    }
    return total(sum);
}

float Screen::rough(std::uint32_t token, const float* h) const {
    const std::uint8_t* p = &copy[std::size_t{token} * row_bytes(cols_)];
    double sum = 0;
    for (std::uint32_t i = 0; i < cols_; ++i)
        sum += double{h[i]} * (((p[i / 64 * 16 + i % 64 / 16 * 4 + i % 4] >> (2 * (i % 16 / 4))) & 3) - 1.5);
    float scale;
    std::memcpy(&scale, p + cols_ / 4, 4);
    return static_cast<float>(sum * scale);
}

std::uint32_t Screen::settle(float* scores, const float* h, float sure, float below) const {
    std::vector<std::pair<float, std::int32_t>> first;
    largest(scores, count_, 16, first);
    float best = -INFINITY;
    for (auto& [v, t] : first) best = std::max(best, exact(static_cast<std::uint32_t>(t), h));
    const float margin = sure * length(h, cols_);
    std::vector<std::uint32_t> open;
    const __m256 m = _mm256_set1_ps(margin), b = _mm256_set1_ps(best - below);
    for (std::uint32_t i = 0; i < count_; i += 8) {
        const int hit = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_fmadd_ps(_mm256_loadu_ps(&lost_[i]), m, _mm256_loadu_ps(scores + i)), b, _CMP_GE_OQ));
        for (std::uint32_t x = static_cast<std::uint32_t>(hit); x; x &= x - 1) open.push_back(i + _tzcnt_u32(x));
    }
    for (auto& [v, t] : first) open.push_back(static_cast<std::uint32_t>(t));
    std::sort(open.begin(), open.end());
    open.erase(std::unique(open.begin(), open.end()), open.end());
    for (std::uint32_t t : open) scores[t] = exact(t, h);
    // A token left out may have a higher score in the copy than its true logit: it must not look like the best.
    std::size_t next = 0;
    const __m256 low = _mm256_set1_ps(best - below);
    for (std::uint32_t i = 0; i < count_; i += 8) {
        const int hit = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(scores + i), low, _CMP_GT_OQ));
        for (std::uint32_t x = static_cast<std::uint32_t>(hit); x; x &= x - 1) {
            const std::uint32_t t = i + _tzcnt_u32(x);
            while (next < open.size() && open[next] < t) ++next;
            if (next == open.size() || open[next] != t) scores[t] = best - below;
        }
    }
    return static_cast<std::uint32_t>(open.size());
}

Screen::Audit Screen::audit(const float* scores, const float* h, std::int32_t best, par::Pool& pool) const {
    const float size = length(h, cols_);
    constexpr std::uint32_t part = 4096;
    struct Part { double square = 0; float worst = 0, top = -INFINITY; };
    std::vector<Part> parts((count_ + part - 1) / part);
    pool.for_each(static_cast<std::int64_t>(parts.size()), [&](std::int64_t p, int) {
        Part& o = parts[static_cast<std::size_t>(p)];
        for (std::uint32_t t = static_cast<std::uint32_t>(p) * part; t < std::min(count_, static_cast<std::uint32_t>(p + 1) * part); ++t) {
            const float e = exact(t, h), z = (e - scores[t]) / (lost_[t] * size + 1e-20f);
            o.square += double{z} * z, o.worst = std::max(o.worst, z), o.top = std::max(o.top, e);
        }
    });
    Audit a;
    double square = 0;
    float top = -INFINITY;
    for (const Part& p : parts) square += p.square, a.worst = std::max(a.worst, p.worst), top = std::max(top, p.top);
    a.spread = static_cast<float>(std::sqrt(square / count_));
    if (!copy.empty()) for (std::uint32_t t = 0; t < count_; t += 997) a.card = std::max(a.card, std::abs(rough(t, h) - scores[t]));
    a.missed = exact(static_cast<std::uint32_t>(best), h) < top;
    return a;
}

void largest(const float* x, std::uint32_t n, std::uint32_t k, std::vector<std::pair<float, std::int32_t>>& kept) {
    kept.clear();
    kept.reserve(4096);
    float floor = -INFINITY;
    const auto cut = [&] {
        std::nth_element(kept.begin(), kept.begin() + k - 1, kept.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        kept.resize(k), floor = kept.back().first;
    };
    for (std::uint32_t i = 0; i < n; i += 16) {
        const __m256 a = _mm256_max_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(x + i + 8));
        if (!_mm256_movemask_ps(_mm256_cmp_ps(a, _mm256_set1_ps(floor), _CMP_GT_OQ))) continue;
        for (std::uint32_t j = i; j < i + 16; ++j) if (x[j] > floor) kept.push_back({x[j], static_cast<std::int32_t>(j)});
        if (kept.size() > 256 + k) cut();
    }
    cut();
}

}  // namespace eng::nemo
