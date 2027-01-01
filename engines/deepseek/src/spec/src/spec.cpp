#include "eng/spec/spec.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <functional>
#include <iterator>
#include <utility>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#define ENG_SPEC_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define ENG_SPEC_X86 0
#endif
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace eng::spec {
Rng::Rng(std::uint64_t seed) {
    for (auto& word : s_) {
        auto z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        word = z ^ (z >> 31);
    }
}
std::uint64_t Rng::next() {
    const auto value = std::rotl(s_[0] + s_[3], 23) + s_[0];
    const auto shift = s_[1] << 17;
    s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
    s_[2] ^= shift; s_[3] = std::rotl(s_[3], 45);
    return value;
}
double Rng::uniform() { return static_cast<double>(next() >> 11) * 0x1p-53; }

namespace {
enum class Kernel : std::uint8_t { Scalar, Avx2, Avx512 };

#if ENG_SPEC_X86
#if defined(__GNUC__) || defined(__clang__)
#define ENG_AVX2 __attribute__((target("avx2,fma"), noinline))
#define ENG_AVX512 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,fma"), noinline))
#else
#define ENG_AVX2 __declspec(noinline)
#define ENG_AVX512 __declspec(noinline)
#endif

void cpu_info(int (&regs)[4], unsigned leaf, unsigned subleaf) {
#if defined(_MSC_VER)
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
#else
    unsigned a, b, c, d;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    regs[0] = static_cast<int>(a);
    regs[1] = static_cast<int>(b);
    regs[2] = static_cast<int>(c);
    regs[3] = static_cast<int>(d);
#endif
}

std::uint64_t xstate() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned low, high;
    __asm__ volatile ("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<std::uint64_t>(high) << 32) | low;
#endif
}
#endif

Kernel hardware_kernel() {
#if ENG_SPEC_X86
    int regs[4]{};
    cpu_info(regs, 0, 0);
    if (regs[0] < 7) return Kernel::Scalar;
    cpu_info(regs, 1, 0);
    constexpr unsigned required_leaf1 = (1u << 12) | (1u << 27) | (1u << 28);
    if ((static_cast<unsigned>(regs[2]) & required_leaf1) != required_leaf1) return Kernel::Scalar;
    const auto enabled = xstate();
    if ((enabled & 0x6u) != 0x6u) return Kernel::Scalar;
    cpu_info(regs, 7, 0);
    const auto flags = static_cast<unsigned>(regs[1]);
    if ((flags & (1u << 5)) == 0) return Kernel::Scalar;
    constexpr unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    if ((flags & avx512) == avx512 && (enabled & 0xe6u) == 0xe6u) return Kernel::Avx512;
    return Kernel::Avx2;
#else
    return Kernel::Scalar;
#endif
}

Kernel selected_kernel() {
    static const Kernel kernel = hardware_kernel();
    return kernel;
}

constexpr float negative_infinity = -std::numeric_limits<float>::infinity();
constexpr float positive_infinity = std::numeric_limits<float>::infinity();
constexpr float cutoff = -87.f;
constexpr float log2e = 1.44269504088896341f;
constexpr float log2_hi = 0.693145751953125f;
constexpr float log2_lo = 0.000001428606765330187f;

float scalar_max(std::span<const float> row) {
    float maximum = negative_infinity;
    for (const float x : row) if (x > maximum) maximum = x;
    return maximum;
}

double exact_weight(float x, float maximum, float temperature) {
    if (x == maximum) return 1.;
    if (!std::isfinite(x) || maximum == positive_infinity) return 0.;
    const double exponent = (static_cast<double>(x) - maximum) / temperature;
    return exponent >= cutoff ? std::exp(exponent) : 0.;
}

float rounded_up(double threshold) {
    const auto max = static_cast<double>(std::numeric_limits<float>::max());
    if (threshold < -max) return -std::numeric_limits<float>::max();
    if (threshold > max) return positive_infinity;
    const auto nearest = static_cast<float>(threshold);
    return static_cast<double>(nearest) < threshold ? std::nextafter(nearest, positive_infinity) : nearest;
}

struct Boundary {
    float logit = negative_infinity;
    Token id = std::numeric_limits<Token>::max();

    bool contains(float x, Token token) const {
        return x > logit || (x == logit && token <= id);
    }
};

enum class Operation { Weights, Band, Validate };

struct Buffer {
    const float* input = nullptr;
    float* output = nullptr;
    Token* candidates = nullptr;
    std::size_t length = 0;
    float maximum = 0;
    float inv_temperature = 1;
    float floor = negative_infinity;
    Boundary top_k;
    float lower = negative_infinity;
    float upper = positive_infinity;
};

struct Totals {
    double sum = 0;
    double above = 0;
    std::size_t count = 0;
    bool valid = true;
};

template<Operation op>
void scalar_piece(const Buffer& b, std::size_t begin, float temperature, Totals& result) {
    for (std::size_t i = begin; i < b.length; ++i) {
        const auto token = static_cast<Token>(i);
        const float input = b.input[i];
        if constexpr (op == Operation::Validate) {
            result.valid &= input >= 0.f && input <= 1.f;
            result.sum += input;
        } else if constexpr (op == Operation::Band) {
            const float weight = b.output[i];
            if (input > b.upper) result.above += weight;
            else if (input >= b.lower && weight > 0) {
                result.sum += weight;
                b.candidates[result.count++] = token;
            }
        } else {
            const float weight = b.top_k.contains(input, token) ?
                static_cast<float>(exact_weight(input, b.maximum, temperature)) : 0.f;
            result.sum += weight;
            if (b.output) b.output[i] = weight;
        }
    }
}

#if ENG_SPEC_X86
ENG_AVX2 float maximum_avx2(const float* row, std::size_t size) {
    const auto floor = _mm256_set1_ps(negative_infinity);
    auto upper = floor;
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) upper = _mm256_max_ps(upper, _mm256_max_ps(_mm256_loadu_ps(row + i), floor));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, upper);
    return std::max(scalar_max(lanes), scalar_max({row + i, size - i}));
}

ENG_AVX512 float maximum_avx512(const float* row, std::size_t size) {
    const auto floor = _mm512_set1_ps(negative_infinity);
    auto upper = floor;
    std::size_t i = 0;
    for (; i + 16 <= size; i += 16) upper = _mm512_max_ps(upper, _mm512_max_ps(_mm512_loadu_ps(row + i), floor));
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, upper);
    return std::max(scalar_max(lanes), scalar_max({row + i, size - i}));
}

ENG_AVX2 Token first_avx2(const float* row, std::size_t size, float key) {
    const auto match = _mm256_set1_ps(key);
    std::size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        const auto bits = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(
            _mm256_loadu_ps(row + i), match, _CMP_EQ_OQ)));
        if (bits) return static_cast<Token>(i + static_cast<unsigned>(std::countr_zero(bits)));
    }
    while (i < size && row[i] != key) ++i;
    return static_cast<Token>(i);
}

ENG_AVX512 Token first_avx512(const float* row, std::size_t size, float key) {
    const auto match = _mm512_set1_ps(key);
    std::size_t i = 0;
    for (; i + 16 <= size; i += 16) {
        const auto bits = static_cast<unsigned>(_mm512_cmp_ps_mask(_mm512_loadu_ps(row + i), match, _CMP_EQ_OQ));
        if (bits) return static_cast<Token>(i + static_cast<unsigned>(std::countr_zero(bits)));
    }
    while (i < size && row[i] != key) ++i;
    return static_cast<Token>(i);
}

template<Operation op, bool store, bool limited>
ENG_AVX2 Totals run_avx2(const Buffer& b, float temperature) {
    auto sum_lo = _mm256_setzero_pd();
    auto sum_hi = _mm256_setzero_pd();
    auto above_lo = _mm256_setzero_pd();
    auto above_hi = _mm256_setzero_pd();
    const auto zero = _mm256_setzero_ps();
    const auto one = _mm256_set1_ps(1);
    const auto best = _mm256_set1_ps(b.maximum);
    const auto inv = _mm256_set1_ps(b.inv_temperature);
    const auto floor = _mm256_set1_ps(b.floor);
    const auto neg87 = _mm256_set1_ps(cutoff);
    const auto lower = _mm256_set1_ps(b.lower);
    const auto upper = _mm256_set1_ps(b.upper);
    const auto limit = _mm256_set1_ps(b.top_k.logit);
    const auto last = _mm256_set1_epi32(b.top_k.id);
    const auto lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    Totals result;
    unsigned invalid = 0;
    std::size_t i = 0;
    for (; i + 8 <= b.length; i += 8) {
        const auto input = _mm256_loadu_ps(b.input + i);
        __m256 weights;
        if constexpr (op == Operation::Weights) {
            auto eligible = _mm256_cmp_ps(input, floor, _CMP_GE_OQ);
            if constexpr (limited) {
                const auto ids = _mm256_add_epi32(_mm256_set1_epi32(static_cast<Token>(i)), lane);
                eligible = _mm256_and_ps(eligible, _mm256_or_ps(_mm256_cmp_ps(input, limit, _CMP_GT_OQ),
                    _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(ids, last)),
                                    _mm256_cmp_ps(input, limit, _CMP_EQ_OQ))));
            }
            const auto x = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(input, best), inv), neg87), zero);
            const auto n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(log2e)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            auto r = _mm256_fnmadd_ps(n, _mm256_set1_ps(log2_hi), x);
            r = _mm256_fnmadd_ps(n, _mm256_set1_ps(log2_lo), r);
            auto poly = _mm256_set1_ps(1.f / 5040.f);
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.f / 720.f));
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.f / 120.f));
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.f / 24.f));
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.f / 6.f));
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(.5f));
            poly = _mm256_fmadd_ps(poly, r, one);
            poly = _mm256_fmadd_ps(poly, r, one);
            const auto scale = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
            weights = _mm256_and_ps(eligible, _mm256_mul_ps(poly, _mm256_castsi256_ps(scale)));
            if constexpr (store) _mm256_storeu_ps(b.output + i, weights);
        } else if constexpr (op == Operation::Band) {
            const auto all = _mm256_loadu_ps(b.output + i);
            const auto higher = _mm256_cmp_ps(input, upper, _CMP_GT_OQ);
            const auto band = _mm256_andnot_ps(higher, _mm256_and_ps(_mm256_cmp_ps(input, lower, _CMP_GE_OQ),
                                                                     _mm256_cmp_ps(all, zero, _CMP_GT_OQ)));
            const auto high_weights = _mm256_and_ps(all, higher);
            above_lo = _mm256_add_pd(above_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(high_weights)));
            above_hi = _mm256_add_pd(above_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(high_weights, 1)));
            auto mask = static_cast<unsigned>(_mm256_movemask_ps(band));
            while (mask) {
                b.candidates[result.count++] = static_cast<Token>(i + static_cast<unsigned>(std::countr_zero(mask)));
                mask &= mask - 1;
            }
            weights = _mm256_and_ps(all, band);
        } else {
            const auto valid = _mm256_and_ps(_mm256_cmp_ps(input, zero, _CMP_GE_OQ), _mm256_cmp_ps(input, one, _CMP_LE_OQ));
            invalid |= static_cast<unsigned>(_mm256_movemask_ps(valid)) ^ 0xffu;
            weights = input;
        }
        sum_lo = _mm256_add_pd(sum_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(weights)));
        sum_hi = _mm256_add_pd(sum_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(weights, 1)));
    }
    alignas(32) double sums[4];
    _mm256_store_pd(sums, _mm256_add_pd(sum_lo, sum_hi));
    result.sum = sums[0] + sums[1] + sums[2] + sums[3];
    if constexpr (op == Operation::Band) {
        _mm256_store_pd(sums, _mm256_add_pd(above_lo, above_hi));
        result.above = sums[0] + sums[1] + sums[2] + sums[3];
    }
    result.valid = invalid == 0;
    scalar_piece<op>(b, i, temperature, result);
    return result;
}

template<Operation op, bool store, bool limited>
ENG_AVX512 Totals run_avx512(const Buffer& b, float temperature) {
    auto sum_lo = _mm512_setzero_pd();
    auto sum_hi = _mm512_setzero_pd();
    auto above_lo = _mm512_setzero_pd();
    auto above_hi = _mm512_setzero_pd();
    const auto zero = _mm512_setzero_ps();
    const auto one = _mm512_set1_ps(1);
    const auto best = _mm512_set1_ps(b.maximum);
    const auto inv = _mm512_set1_ps(b.inv_temperature);
    const auto floor = _mm512_set1_ps(b.floor);
    const auto neg87 = _mm512_set1_ps(cutoff);
    const auto lower = _mm512_set1_ps(b.lower);
    const auto upper = _mm512_set1_ps(b.upper);
    const auto limit = _mm512_set1_ps(b.top_k.logit);
    const auto last = _mm512_set1_epi32(b.top_k.id);
    const auto lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    Totals result;
    unsigned invalid = 0;
    std::size_t i = 0;
    for (; i + 16 <= b.length; i += 16) {
        const auto input = _mm512_loadu_ps(b.input + i);
        __m512 weights;
        if constexpr (op == Operation::Weights) {
            auto eligible = _mm512_cmp_ps_mask(input, floor, _CMP_GE_OQ);
            if constexpr (limited) {
                const auto ids = _mm512_add_epi32(_mm512_set1_epi32(static_cast<Token>(i)), lane);
                const auto ties = _mm512_cmp_ps_mask(input, limit, _CMP_EQ_OQ) & _mm512_cmp_epi32_mask(ids, last, _MM_CMPINT_LE);
                eligible = static_cast<__mmask16>(eligible & (_mm512_cmp_ps_mask(input, limit, _CMP_GT_OQ) | ties));
            }
            const auto x = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(input, best), inv), neg87), zero);
            const auto n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(log2e)),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            auto r = _mm512_fnmadd_ps(n, _mm512_set1_ps(log2_hi), x);
            r = _mm512_fnmadd_ps(n, _mm512_set1_ps(log2_lo), r);
            auto poly = _mm512_set1_ps(1.f / 5040.f);
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.f / 720.f));
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.f / 120.f));
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.f / 24.f));
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(1.f / 6.f));
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(.5f));
            poly = _mm512_fmadd_ps(poly, r, one);
            poly = _mm512_fmadd_ps(poly, r, one);
            const auto scale = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvttps_epi32(n), _mm512_set1_epi32(127)), 23);
            weights = _mm512_maskz_mul_ps(eligible, poly, _mm512_castsi512_ps(scale));
            if constexpr (store) _mm512_storeu_ps(b.output + i, weights);
        } else if constexpr (op == Operation::Band) {
            const auto all = _mm512_loadu_ps(b.output + i);
            const auto higher = _mm512_cmp_ps_mask(input, upper, _CMP_GT_OQ);
            const auto band = static_cast<__mmask16>(_mm512_cmp_ps_mask(input, lower, _CMP_GE_OQ) &
                ~higher & _mm512_cmp_ps_mask(all, zero, _CMP_GT_OQ));
            const auto high_weights = _mm512_maskz_mov_ps(higher, all);
            above_lo = _mm512_add_pd(above_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(high_weights)));
            above_hi = _mm512_add_pd(above_hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(high_weights, 1)));
            if (band) {
                const auto ids = _mm512_add_epi32(_mm512_set1_epi32(static_cast<Token>(i)), lane);
                _mm512_mask_compressstoreu_epi32(b.candidates + result.count, band, ids);
                result.count += static_cast<unsigned>(std::popcount(static_cast<unsigned>(band)));
            }
            weights = _mm512_maskz_mov_ps(band, all);
        } else {
            const auto valid = _mm512_cmp_ps_mask(input, zero, _CMP_GE_OQ) & _mm512_cmp_ps_mask(input, one, _CMP_LE_OQ);
            invalid |= static_cast<unsigned>(valid) ^ 0xffffu;
            weights = input;
        }
        sum_lo = _mm512_add_pd(sum_lo, _mm512_cvtps_pd(_mm512_castps512_ps256(weights)));
        sum_hi = _mm512_add_pd(sum_hi, _mm512_cvtps_pd(_mm512_extractf32x8_ps(weights, 1)));
    }
    alignas(64) double sums[8];
    _mm512_store_pd(sums, _mm512_add_pd(sum_lo, sum_hi));
    result.sum = std::accumulate(std::begin(sums), std::end(sums), 0.);
    if constexpr (op == Operation::Band) {
        _mm512_store_pd(sums, _mm512_add_pd(above_lo, above_hi));
        result.above = std::accumulate(std::begin(sums), std::end(sums), 0.);
    }
    result.valid = invalid == 0;
    scalar_piece<op>(b, i, temperature, result);
    return result;
}
#endif

float maximum_of(std::span<const float> row, Kernel kernel) {
#if ENG_SPEC_X86
    if (kernel == Kernel::Avx512) return maximum_avx512(row.data(), row.size());
    if (kernel == Kernel::Avx2) return maximum_avx2(row.data(), row.size());
#else
    static_cast<void>(kernel);
#endif
    return scalar_max(row);
}

Token first_max(std::span<const float> row, float maximum, Kernel kernel) {
#if ENG_SPEC_X86
    if (kernel == Kernel::Avx512) return first_avx512(row.data(), row.size(), maximum);
    if (kernel == Kernel::Avx2) return first_avx2(row.data(), row.size(), maximum);
#else
    static_cast<void>(kernel);
#endif
    return static_cast<Token>(std::find(row.begin(), row.end(), maximum) - row.begin());
}

float validated_max(std::span<const float> row, Kernel kernel) {
    const auto maximum = maximum_of(row, kernel);
    if (maximum == negative_infinity ||
        (maximum == positive_infinity && std::none_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })))
        throw std::invalid_argument("no finite logit");
    return maximum;
}

template<Operation op, bool store = false, bool limited = false>
Totals run_buffer(const Buffer& buffer, float temperature, Kernel kernel) {
#if ENG_SPEC_X86
    if (kernel == Kernel::Avx512) return run_avx512<op, store, limited>(buffer, temperature);
    if (kernel == Kernel::Avx2) return run_avx2<op, store, limited>(buffer, temperature);
#else
    static_cast<void>(kernel);
#endif
    Totals result;
    scalar_piece<op>(buffer, 0, temperature, result);
    return result;
}

float logit_key(float x) { return std::isnan(x) ? negative_infinity : x; }

struct Better {
    std::span<const float> row;
    bool operator()(Token a, Token b) const {
        const auto x = logit_key(row[a]);
        const auto y = logit_key(row[b]);
        return x == y ? a < b : x > y;
    }
};

Boundary top_k_cut(std::span<const float> row, std::span<Token> heap) {
    const Better better{row};
    std::iota(heap.begin(), heap.end(), Token{0});
    std::make_heap(heap.begin(), heap.end(), better);
    float threshold = logit_key(row[heap.front()]);
    for (std::size_t i = heap.size(); i < row.size(); ++i) {
        if (!(row[i] > threshold)) continue;
        std::pop_heap(heap.begin(), heap.end(), better);
        heap.back() = static_cast<Token>(i);
        std::push_heap(heap.begin(), heap.end(), better);
        threshold = logit_key(row[heap.front()]);
    }
    return {threshold, heap.front()};
}

struct Scratch {
    std::span<float> weights;
    std::span<Token> order;
    std::span<double> precise;
};

struct Distribution {
    double mass = 0;
    float maximum = 0;
    float temperature = 1;
    Boundary top_k;
    Boundary nucleus;
    float min_logit = negative_infinity;
    bool stored = false;
    bool refined = false;
    std::size_t sparse_count = 0;

    bool keeps(std::span<const float> row, Token token) const {
        const auto x = row[token];
        return x >= min_logit && top_k.contains(x, token) && nucleus.contains(x, token);
    }
    double weight(std::span<const float> row, const Scratch& scratch, Token token) const {
        if (!keeps(row, token)) return 0;
        if (refined) return scratch.precise[token];
        if (stored) return scratch.weights[token];
        return static_cast<float>(exact_weight(row[token], maximum, temperature));
    }
};

Buffer make_buffer(std::span<const float> row, const Distribution& p, float* weights) {
    Buffer b;
    b.input = row.data();
    b.length = row.size();
    b.output = weights;
    b.maximum = p.maximum;
    b.inv_temperature = 1.f / p.temperature;
    b.floor = rounded_up(static_cast<double>(p.maximum) + cutoff * static_cast<double>(p.temperature));
    b.top_k = p.top_k;
    return b;
}

double dense_weights(std::span<const float> row, const Distribution& p, float* output,
                     Kernel kernel, bool restricted) {
    auto b = make_buffer(row, p, output);
    if (p.maximum == positive_infinity || !std::isfinite(b.inv_temperature) || p.temperature > 1e30f)
        kernel = Kernel::Scalar;
    if (output && restricted)
        return run_buffer<Operation::Weights, true, true>(b, p.temperature, kernel).sum;
    if (output) return run_buffer<Operation::Weights, true>(b, p.temperature, kernel).sum;
    return run_buffer<Operation::Weights>(b, p.temperature, kernel).sum;
}

struct Crossing { Token id = 0; double before = 0; double after = 0; };

template<class Weight>
Crossing crossing(std::span<Token> candidates, const Better& better, double target,
                  double before, const Weight& weight) {
    // Partition a broad boundary band without sorting it. Only the small final band is sorted.
    while (candidates.size() > 96) {
        const auto midpoint = candidates.size() / 2;
        auto middle = candidates.begin() + static_cast<std::ptrdiff_t>(midpoint);
        std::nth_element(candidates.begin(), middle, candidates.end(), better);
        double high = before;
        for (const Token token : candidates.first(midpoint)) high += weight(token);
        if (high >= target) candidates = candidates.first(midpoint);
        else {
            before = high;
            candidates = candidates.subspan(midpoint);
        }
    }
    std::sort(candidates.begin(), candidates.end(), better);
    double previous = before;
    Token last = candidates.front();
    for (const Token token : candidates) {
        last = token;
        previous = before;
        before += weight(token);
        if (before >= target) break;
    }
    return {last, previous, before};
}

std::pair<float, float> sample_band(std::span<const float> row, std::span<const float> weights, float top_p) {
    constexpr std::size_t sample_count = 256;
    std::array<Token, sample_count> sample{};
    const auto step = std::max(std::size_t{1}, row.size() / sample_count);
    std::size_t count = 0;
    double mass = 0.;
    for (std::size_t i = step / 2; i < row.size() && count < sample.size(); i += step) {
        if (weights[i] == 0) continue;
        sample[count++] = static_cast<Token>(i);
        mass += weights[i];
    }
    if (count < 4) return {negative_infinity, positive_infinity};
    std::sort(sample.begin(), sample.begin() + static_cast<std::ptrdiff_t>(count), Better{row});
    const double early = mass * std::max(0., static_cast<double>(top_p) - .035);
    const double late = mass * std::min(1., static_cast<double>(top_p) + .035);
    double sum = 0.;
    float upper = positive_infinity, lower = negative_infinity;
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = sample[i];
        sum += weights[id];
        if (upper == positive_infinity && sum >= early) upper = row[id];
        if (sum >= late) { lower = row[id]; break; }
    }
    return {lower, upper};
}

// For weights in [0,1], Jensen bounds sum(-w log(w)) by M log(N/M).
// The error in comparing prefix mass to top_p * total is the error of the
// prefix scaled by (1 - top_p) plus the error of the suffix scaled by top_p.
double threshold_uncertainty(double prefix, double mass, double top_p, std::size_t count) {
    const auto error = [count](double portion) {
        if (portion <= 0.) return 0.;
        return portion * (4e-7 + 2.5e-7 * std::log(static_cast<double>(count) / portion));
    };
    return (1. - top_p) * error(prefix) + top_p * error(mass - prefix) + mass * 2e-13;
}

Crossing precise_nucleus(std::span<const float> row, const Scratch& scratch, Distribution& p, float top_p) {
    double mass = 0.;
    std::size_t count = 0;
    for (std::size_t i = 0; i < row.size(); ++i) {
        const auto id = static_cast<Token>(i);
        const float x = row[i];
        const double weight = p.top_k.contains(x, id) ? exact_weight(x, p.maximum, p.temperature) : 0.;
        scratch.precise[i] = weight;
        if (weight > 0) {
            mass += weight;
            scratch.order[count++] = id;
        }
    }
    p.refined = true;
    return crossing(scratch.order.first(count), Better{row}, mass * top_p, 0.,
                    [&](Token id) { return scratch.precise[id]; });
}

std::size_t check_vocab(std::size_t n) {
    if (!n || n > static_cast<std::size_t>(std::numeric_limits<Token>::max()) ||
        n > std::numeric_limits<std::size_t>::max() / (kMaxWindow + 1))
        throw std::invalid_argument("invalid vocabulary size");
    return n;
}

void validate_params(const SamplingParams& p, std::size_t size) {
    if (!std::isfinite(p.temperature) || p.temperature < 0 ||
        !(p.top_p > 0 && p.top_p <= 1) || !(p.min_p >= 0 && p.min_p < 1) ||
        p.top_k < 0 || static_cast<std::size_t>(p.top_k) > size)
        throw std::invalid_argument("invalid sampling parameters");
}

Distribution prepare(std::span<const float> row, const SamplingParams& params, float maximum,
                     const Scratch& scratch, Kernel kernel, bool materialize) {
    Distribution p;
    p.maximum = maximum;
    p.temperature = params.temperature;
    const auto k = static_cast<std::size_t>(params.top_k);
    const bool restricted = k != 0 && k < row.size();
    if (restricted) p.top_k = top_k_cut(row, scratch.order.first(k));
    if (params.min_p > 0.f && maximum != positive_infinity)
        p.min_logit = rounded_up(static_cast<double>(maximum) + params.temperature * std::log(static_cast<double>(params.min_p)));

    if (restricted && k <= 128) {
        auto ids = scratch.order.first(k);
        const Better better{row};
        double total = 0.;
        for (const auto id : ids) {
            const double weight = exact_weight(row[id], maximum, p.temperature);
            scratch.precise[id] = weight;
            total += weight;
        }
        p.refined = true;
        if (params.top_p < 1.f) {
            const auto cut = crossing(ids, better, total * params.top_p, 0.,
                                      [&](Token id) { return scratch.precise[id]; });
            p.nucleus = {row[cut.id], cut.id};
        }
        p.sparse_count = k;
        for (const auto id : ids) if (p.keeps(row, id)) p.mass += scratch.precise[id];
        return p;
    }

    const bool filtered = params.top_p < 1.f || params.min_p > 0.f;
    p.stored = materialize || filtered || restricted;
    const auto mass = dense_weights(row, p, p.stored ? scratch.weights.data() : nullptr, kernel, restricted);
    if (params.top_p < 1.f) {
        const double target = mass * params.top_p;
        if (target + threshold_uncertainty(1., mass, params.top_p, row.size()) < 1.) {
            p.nucleus = {maximum, first_max(row, maximum, kernel)};
            p.mass = 1.;
            return p;
        }
        auto b = make_buffer(row, p, scratch.weights.data());
        b.candidates = scratch.order.data();
        const auto [low, high] = sample_band(row, scratch.weights, params.top_p);
        b.lower = low;
        b.upper = high;
        auto band = run_buffer<Operation::Band>(b, p.temperature, kernel);
        if (band.above >= target || band.above + band.sum < target || !band.count) {
            b.lower = band.above + band.sum < target ? negative_infinity : low;
            b.upper = band.above >= target ? positive_infinity : high;
            band = run_buffer<Operation::Band>(b, p.temperature, kernel);
        }
        Crossing cut = band.count ?
            crossing(scratch.order.first(band.count), Better{row}, target, band.above,
                     [&](Token id) { return scratch.weights[id]; }) :
            precise_nucleus(row, scratch, p, params.top_p);
        if (!p.refined &&
            (target - cut.before <= threshold_uncertainty(cut.before, mass, params.top_p, row.size()) ||
             cut.after - target <= threshold_uncertainty(cut.after, mass, params.top_p, row.size())))
            cut = precise_nucleus(row, scratch, p, params.top_p);
        p.nucleus = {row[cut.id], cut.id};
        if (params.min_p == 0.f) {
            p.mass = cut.after;
            return p;
        }
    }
    if (params.min_p == 0.f) p.mass = mass;
    else {
        for (std::size_t i = 0; i < row.size(); ++i) p.mass += p.weight(row, scratch, static_cast<Token>(i));
    }
    return p;
}

void write_probabilities(std::span<const float> logits, const SamplingParams& params,
                         std::span<float> out, const Scratch& scratch, Kernel kernel) {
    const auto maximum = validated_max(logits, kernel);
    if (params.temperature == 0) {
        const auto best = first_max(logits, maximum, kernel);
        std::fill(out.begin(), out.end(), 0.f);
        out[best] = 1.f;
        return;
    }
    const auto p = prepare(logits, params, maximum, scratch, kernel, true);
    const auto scale = 1. / p.mass;
    if (p.sparse_count) {
        std::fill(out.begin(), out.end(), 0.f);
        for (const auto id : scratch.order.first(p.sparse_count))
            out[id] = static_cast<float>(scale * p.weight(logits, scratch, id));
        return;
    }
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<float>(scale * p.weight(logits, scratch, static_cast<Token>(i)));
}

template<class Weight>
Token draw_dense(std::size_t count, double mass, const Weight& weight, Rng& rng) {
    double roll = rng.uniform() * mass;
    Token last = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = static_cast<Token>(i);
        const double value = weight(id);
        if (value > 0) last = id;
        if ((roll -= value) < 0.) return id;
    }
    return last;
}

Token draw_distribution(std::span<const float> row, const Scratch& scratch, const Distribution& p,
                        Rng& rng) {
    if (p.sparse_count) {
        auto ids = scratch.order.first(p.sparse_count);
        std::sort(ids.begin(), ids.end());
        const auto rank = draw_dense(ids.size(), p.mass,
            [&](Token index) { return p.weight(row, scratch, ids[index]); }, rng);
        return ids[rank];
    }
    if (p.stored && !p.refined && p.top_k.logit == negative_infinity &&
        p.nucleus.logit == negative_infinity && p.min_logit == negative_infinity)
        return draw_dense(row.size(), p.mass, [&](Token id) { return scratch.weights[id]; }, rng);
    return draw_dense(row.size(), p.mass, [&](Token id) { return p.weight(row, scratch, id); }, rng);
}

double validate_q(std::span<const float> q, Token token, Kernel kernel) {
    Buffer buffer;
    buffer.input = q.data();
    buffer.length = q.size();
    const auto result = run_buffer<Operation::Validate>(buffer, 1.f, kernel);
    if (!result.valid || std::abs(result.sum - 1.) > 1e-3 || !(q[token] > 0.f))
        throw std::invalid_argument("invalid draft probability row");
    return result.sum;
}
}  // namespace

Sampler::Sampler(std::size_t n)
    : vocab_(check_vocab(n)), scratch_(n), order_(n), precise_(n), input_(n),
      kernel_(static_cast<std::uint8_t>(selected_kernel())) {}
std::size_t Sampler::vocab() const { return vocab_; }

void Sampler::probabilities(std::span<const float> logits, const SamplingParams& params, std::span<float> out) {
    if (logits.size() != vocab_ || out.size() != vocab_) throw std::invalid_argument("invalid sampling dimensions");
    validate_params(params, vocab_);
    const Scratch scratch{scratch_, order_, precise_};
    // Keep an overlapping input readable until every cutoff decision has been made.
    const std::less<const float*> less;
    if (less(logits.data(), out.data() + out.size()) && less(out.data(), logits.data() + logits.size())) {
        std::copy(logits.begin(), logits.end(), input_.begin());
        logits = input_;
    }
    write_probabilities(logits, params, out, scratch, static_cast<Kernel>(kernel_));
}

Token Sampler::sample(std::span<const float> logits, const SamplingParams& params, Rng& rng) {
    if (logits.size() != vocab_) throw std::invalid_argument("invalid sampling dimensions");
    validate_params(params, vocab_);
    const auto kernel = static_cast<Kernel>(kernel_);
    const auto maximum = validated_max(logits, kernel);
    if (params.temperature == 0) return first_max(logits, maximum, kernel);
    const Scratch scratch{scratch_, order_, precise_};
    const auto p = prepare(logits, params, maximum, scratch, kernel, true);
    return draw_distribution(logits, scratch, p, rng);
}

Verdict verify(Sampler& sampler, std::span<const float> logits, const Draft& draft,
               const SamplingParams& params, Rng& rng) {
    const auto n = draft.tokens.size(), v = sampler.vocab();
    if (n > kMaxWindow || logits.size() != (n + 1) * v)
        throw std::invalid_argument("invalid verification dimensions");
    validate_params(params, v);
    std::size_t models = 0;
    bool ngram = false;
    for (const auto& token : draft.tokens) {
        if (token.id < 0 || static_cast<std::size_t>(token.id) >= v ||
            !(token.confidence >= 0 && token.confidence <= 1))
            throw std::invalid_argument("invalid draft token");
        if (token.source == Source::Ngram) ngram = true;
        else if (token.source != Source::Model || ngram || ++models > 5)
            throw std::invalid_argument("invalid draft source order");
    }
    if (!draft.q.empty() && draft.q.size() != models * v)
        throw std::invalid_argument("invalid draft probability dimensions");

    const auto kernel = static_cast<Kernel>(sampler.kernel_);
    const Scratch scratch{sampler.scratch_, sampler.order_, sampler.precise_};
    std::array<float, kMaxWindow + 1> maximums{};
    for (std::size_t i = 0; i <= n; ++i)
        maximums[i] = validated_max(logits.subspan(i * v, v), kernel);

    for (std::size_t i = 0; i <= n; ++i) {
        const auto row = logits.subspan(i * v, v);
        const bool stochastic = i < models && !draft.q.empty();
        const auto q = stochastic ? std::span(draft.q).subspan(i * v, v) : std::span<const float>{};
        const Token x = i == n ? 0 : draft.tokens[i].id;
        const double q_mass = stochastic ? validate_q(q, x, kernel) : 1.;
        if (params.temperature == 0) {
            const auto best = first_max(row, maximums[i], kernel);
            if (i == n || best != x) return {static_cast<int>(i), best};
            continue;
        }
        auto p = prepare(row, params, maximums[i], scratch, kernel, i == n);
        if (i == n) return {static_cast<int>(i), draw_distribution(row, scratch, p, rng)};

        const double probability = p.weight(row, scratch, x) / p.mass;
        const double proposal = stochastic ? q[x] / q_mass : 1.;
        if (rng.uniform() < probability / proposal) continue;

        if (!p.stored && !p.refined) {
            p.mass = dense_weights(row, p, scratch.weights.data(), kernel, false);
            p.stored = true;
        }
        const auto residual = [&](Token id) {
            return std::max(0., p.weight(row, scratch, id) / p.mass -
                                 (stochastic ? q[id] / q_mass : (id == x ? 1. : 0.)));
        };
        double mass = 0.;
        if (p.sparse_count) {
            auto ids = scratch.order.first(p.sparse_count);
            std::sort(ids.begin(), ids.end());
            for (const Token id : ids) mass += residual(id);
            if (mass > 0.) {
                const auto rank = draw_dense(ids.size(), mass, [&](Token index) { return residual(ids[index]); }, rng);
                return {static_cast<int>(i), ids[rank]};
            }
        } else {
            for (std::size_t j = 0; j < v; ++j) mass += residual(static_cast<Token>(j));
            if (mass > 0.) return {static_cast<int>(i), draw_dense(v, mass, residual, rng)};
        }
        return {static_cast<int>(i), draw_distribution(row, scratch, p, rng)};
    }
    throw std::logic_error("unreachable verification state");
}

// These entry points keep the test independent of the public Sampler interface. An unsupported
// instruction set cannot be forced, including from the tests.
namespace test_detail {
bool weights(int variant, std::span<const float> input, std::span<float> out) {
    if (variant < 0 || variant > static_cast<int>(selected_kernel()) || input.size() != out.size()) return false;
    Distribution p;
    static_cast<void>(dense_weights(input, p, out.data(), static_cast<Kernel>(variant), false));
    return true;
}
bool probabilities(int variant, std::span<const float> input, const SamplingParams& params,
                   std::span<float> out) {
    if (variant < 0 || variant > static_cast<int>(selected_kernel()) || input.size() != out.size()) return false;
    validate_params(params, check_vocab(input.size()));
    std::vector<float> weights(input.size());
    std::vector<Token> order(input.size());
    std::vector<double> precise(input.size());
    write_probabilities(input, params, out, {weights, order, precise}, static_cast<Kernel>(variant));
    return true;
}
}  // namespace test_detail

struct NgramDrafter::Impl {
    NgramConfig config;
    std::deque<Token> history;
    struct Occurrences {
        std::size_t first = 0;
        std::size_t head = 0;
        std::vector<std::size_t> later;
        std::size_t size() const { return 1 + later.size() - head; }
        std::size_t recent(std::size_t index) const {
            return index < later.size() - head ? later[later.size() - 1 - index] : first;
        }
        void pop_back() { later.pop_back(); }
        void pop_front() {
            first = later[head++];
            if (head * 2 >= later.size()) {
                later.erase(later.begin(), later.begin() + head);
                head = 0;
            }
        }
    };
    using Index = std::unordered_map<std::uint64_t, Occurrences>;
    std::vector<Index> indexes;
    Index& index(int count) { return indexes[count - config.min_match]; }
    const Index& index(int count) const { return indexes[count - config.min_match]; }
    std::size_t base = 0;
    std::size_t end() const { return base + history.size(); }
    Token at(std::size_t index) const { return history[index - base]; }
    static constexpr std::uint64_t factor = 11400714819323198485ULL;
    static std::uint64_t symbol(Token token) { return static_cast<std::uint32_t>(token) + 1ULL; }
    template<class GetToken, class Visit>
    void suffixes(std::size_t end, int length, GetToken get, Visit visit) const {
        std::uint64_t hash = 0, power = 1;
        for (int n = 1; n <= length; ++n) {
            hash += symbol(get(end - n)) * power;
            power *= factor;
            if (n >= config.min_match) visit(n, hash);
        }
    }
    void remove(int count, std::uint64_t hash, bool oldest) {
        auto& table = index(count);
        auto it = table.find(hash);
        if (it->second.size() == 1) table.erase(it);
        else if (oldest) it->second.pop_front();
        else it->second.pop_back();
    }

};
NgramDrafter::NgramDrafter(const NgramConfig& c) {
    if (c.min_match < 1 || c.max_match < c.min_match || c.max_match > 64 ||
        c.max_history <= static_cast<std::size_t>(c.max_match))
        throw std::invalid_argument("invalid ngram configuration");
    impl_ = new Impl{c, {}, std::vector<Impl::Index>(c.max_match - c.min_match + 1), 0};
}
NgramDrafter::~NgramDrafter() { delete impl_; }
std::size_t NgramDrafter::size() const { return impl_->end(); }
void NgramDrafter::clear() { truncate(0); }
void NgramDrafter::append(std::span<const Token> tokens) {
    auto& s = *impl_;
    for (Token token : tokens) {
        const auto end = s.end();
        const auto limit = static_cast<int>(std::min(s.history.size(), static_cast<std::size_t>(s.config.max_match)));
        s.suffixes(end, limit, [&](auto pos) { return s.at(pos); }, [&](int n, std::uint64_t key) {
            auto& table = s.index(n);
            auto it = table.find(key);
            if (it == table.end()) table.emplace(key, Impl::Occurrences{end - n, 0, {}});
            else it->second.later.push_back(end - n);
        });
        s.history.push_back(token);
        if (s.history.size() > s.config.max_history) {
            std::uint64_t hash = 0;
            for (int n = 1; n <= s.config.max_match; ++n) {
                hash = hash * Impl::factor + Impl::symbol(s.at(s.base + n - 1));
                if (n >= s.config.min_match) s.remove(n, hash, true);
            }
            s.history.pop_front();
            ++s.base;
        }
    }
}
void NgramDrafter::truncate(std::size_t length) {
    auto& s = *impl_;
    if (length > size()) throw std::invalid_argument("truncate extends history");
    while (s.end() > length && !s.history.empty()) {
        const auto last = s.end() - 1;
        const auto limit = static_cast<int>(std::min(s.history.size() - 1, static_cast<std::size_t>(s.config.max_match)));
        s.suffixes(last, limit, [&](auto pos) { return s.at(pos); },
            [&](int n, std::uint64_t key) { s.remove(n, key, false); });
        s.history.pop_back();
    }
    if (length < s.base) s.base = length;
}
void NgramDrafter::draft(std::span<const Token> prefix, int count, std::vector<DraftToken>& out) const {
    if (count < 0 || count > kMaxWindow) throw std::invalid_argument("invalid ngram window");
    const auto& s = *impl_;
    std::array<Token, kMaxWindow> proposed{};
    for (int step = 0; step < count; ++step) {
        const auto end = s.end() + prefix.size() + step;
        const auto token_at = [&](std::size_t i) {
            if (i < s.end()) return s.at(i);
            i -= s.end();
            return i < prefix.size() ? prefix[i] : proposed[i - prefix.size()];
        };
        std::array<std::uint64_t, 65> keys{};
        const auto limit = static_cast<int>(std::min(end - s.base, static_cast<std::size_t>(s.config.max_match)));
        s.suffixes(end, limit, token_at, [&](int n, std::uint64_t key) { keys[n] = key; });
        bool found = false;
        for (int n = limit; n >= s.config.min_match && !found; --n) {
            const auto start = end - n;
            const auto& table = s.index(n);
            const auto it = table.find(keys[n]);
            if (it == table.end()) continue;
            unsigned hits = 0, seen = 0;
            Token candidate = 0;
            for (std::size_t i = 0; i < it->second.size() && seen < 32; ++i) {
                const auto pos = it->second.recent(i);
                bool equal = true;
                for (int j = 0; j < n; ++j) equal &= s.at(pos + j) == token_at(start + j);
                if (!equal) continue;
                const Token continuation = s.at(pos + n);
                if (!seen) candidate = continuation;
                ++seen;
                hits += continuation == candidate;
            }
            if (seen) {
                proposed[step] = candidate;
                out.push_back({candidate, static_cast<float>(hits) / static_cast<float>(seen), Source::Ngram});
                found = true;
            }
        }
        if (!found) break;
    }
}
Controller::Controller(const ControllerConfig& c) : config_(c), state_(43) {
    if (!std::isfinite(c.half_life_passes) || c.half_life_passes <= 0 ||
        !std::isfinite(c.min_gain) || c.min_gain < 1 || c.probe_interval < 1)
        throw std::invalid_argument("invalid controller configuration");
}
void Controller::reset() { std::fill(state_.begin(), state_.end(), 0); }
double Controller::acceptance_rate() const { return state_[41] ? state_[40] / state_[41] : 0; }
double Controller::expected_tokens_per_second(int w) const {
    if (w != 0 && (w < kMinWindow || w > kMaxWindow)) throw std::invalid_argument("invalid window");
    const auto i = w * 5;
    if (state_[i]) return 1000 * (1 + state_[i + 1]) / (state_[i + 2] + state_[i + 3]);
    if (w == 0) return 0;
    for (int distance = 1; distance <= 3; ++distance)
        for (const int peer : {w - distance, w + distance})
            if (peer >= kMinWindow && peer <= kMaxWindow && state_[peer * 5]) {
                const int j = peer * 5;
                const auto ratio = static_cast<double>(w) / peer;
                return 1000 * (1 + state_[j + 1] * ratio) /
                    (state_[j + 2] * ratio + state_[j + 3] * (1 + ratio) / 2);
            }
    return 0;
}
int Controller::next_window() const {
    if (!state_[42]) return 5;
    if (!state_[0]) return 0;
    int oldest = 4;
    for (int w = 5; w <= 7; ++w) if (state_[w * 5 + 4] < state_[oldest * 5 + 4]) oldest = w;
    if (state_[42] - state_[oldest * 5 + 4] >= config_.probe_interval &&
        std::fmod(state_[42], config_.probe_interval) == 0) return oldest;
    int best = 0;
    double threshold = expected_tokens_per_second(0) * config_.min_gain;
    for (int w = 4; w <= 7; ++w) {
        const double score = expected_tokens_per_second(w);
        if (score > threshold) { best = w; threshold = score * 1.01; }
    }
    return best;
}
int Controller::trim(std::span<const DraftToken> draft) const {
    const auto limit = std::min(next_window(), static_cast<int>(std::min(draft.size(), std::size_t{7})));
    if (limit < kMinWindow) return 0;
    const bool probe = state_[42] && std::fmod(state_[42], config_.probe_interval) == 0;
    if (probe) return limit;
    int model_count = 0;
    while (model_count < limit && draft[model_count].source == Source::Model) ++model_count;
    // A window must not discard a sampled proposal based on its realized ID or confidence.
    const int minimum = model_count ? std::max(kMinWindow, model_count) : kMinWindow;
    int best = model_count ? minimum : 0;
    double throughput = model_count ? 0 : expected_tokens_per_second(0) * config_.min_gain;
    double survival = 1, tokens = 1;
    for (int w = 1; w <= limit; ++w) {
        const double confidence = draft[w - 1].confidence;
        if (!(confidence >= 0 && confidence <= 1)) throw std::invalid_argument("invalid draft confidence");
        survival *= confidence;
        tokens += survival;
        if (w < minimum) continue;
        const double historical = expected_tokens_per_second(w);
        if (!historical) {
            if (model_count || survival >= std::pow(0.25, w)) best = w;
            continue;
        }
        double accepted = state_[w * 5 + 1];
        if (!state_[w * 5]) {
            for (int distance = 1; distance <= 3; ++distance) {
                bool found = false;
                for (const int peer : {w - distance, w + distance}) {
                    if (peer < kMinWindow || peer > kMaxWindow || !state_[peer * 5]) continue;
                    accepted = state_[peer * 5 + 1] * w / peer;
                    found = true;
                    break;
                }
                if (found) break;
            }
        }
        const double score = historical * tokens / (1 + accepted);
        if (score > throughput) {
            throughput = score * 1.01;
            best = w;
        }
    }
    return best;
}
void Controller::report(const PassReport& p) {
    if ((p.window != 0 && (p.window < 4 || p.window > 7)) ||
        p.accepted < 0 || p.accepted > p.window || !std::isfinite(p.draft_ms) ||
        !std::isfinite(p.verify_ms) || p.draft_ms < 0 || p.verify_ms <= 0)
        throw std::invalid_argument("invalid pass report");
    const auto i = p.window * 5;
    const auto decay = std::exp2(-1 / config_.half_life_passes);
    const auto alpha = state_[i] ? 1 - decay : 1;
    state_[i] = 1;
    state_[i + 1] += alpha * (p.accepted - state_[i + 1]);
    state_[i + 2] += alpha * (p.draft_ms - state_[i + 2]);
    state_[i + 3] += alpha * (p.verify_ms - state_[i + 3]);
    state_[i + 4] = ++state_[42];
    state_[40] = decay * state_[40] + p.accepted;
    state_[41] = decay * state_[41] + p.window;
}
}
