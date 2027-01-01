#include "eng/model/ops.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

#include "linear.h"

namespace eng::model {

void rms_norm(const float* x, const float* weight, int n, float eps, float* out) {
    const double scale = 1.0 / std::sqrt(dot(x, x, n) / n + eps);
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(weight[i] * (x[i] * scale));
}

// ---- Rotary embedding ----

Rope::Rope(int dim, float base, int original_ctx, float factor, float beta_fast, float beta_slow) {
    const double ln_base = std::log(static_cast<double>(base));
    // Pair index whose wavelength makes `turns` turns over the original context.
    const auto pair_for = [&](double turns) {
        return dim * std::log(original_ctx / (turns * 2.0 * std::numbers::pi)) / (2.0 * ln_base);
    };
    double low = 0, high = 0;
    if (original_ctx > 0) {
        low = std::max(std::floor(pair_for(beta_fast)), 0.0);
        high = std::min(std::ceil(pair_for(beta_slow)), dim - 1.0);
    }
    freq_.resize(dim / 2);
    for (int k = 0; k < dim / 2; ++k) {
        const double f = std::exp(-ln_base * 2.0 * k / dim);
        // ramp 0: unchanged; ramp 1: slowed down by `factor`; linear in between.
        const double ramp = original_ctx > 0 ? std::clamp((k - low) / std::max(high - low, 1e-3), 0.0, 1.0) : 0.0;
        freq_[k] = static_cast<float>(f * (1.0 - ramp) + f / factor * ramp);
    }
}

void Rope::apply(float* x, std::int64_t position, bool inverse) const {
    for (std::size_t k = 0; k < freq_.size(); ++k) {
        // The angle is rounded to float as in the reference; the difference shows at large positions.
        const double angle = static_cast<float>(position) * freq_[k];
        const double c = std::cos(angle), s = inverse ? -std::sin(angle) : std::sin(angle);
        const double a = x[2 * k], b = x[2 * k + 1];
        x[2 * k] = static_cast<float>(a * c - b * s);
        x[2 * k + 1] = static_cast<float>(a * s + b * c);
    }
}

// ---- Activation quantisation ----

namespace {

// Keeps `mantissa` fraction bits; below 2^min_exp the step stays constant (subnormals).
float round_minifloat(float x, int mantissa, int min_exp, float limit) {
    const float a = std::fabs(x);
    if (a == 0.0f) return x;
    const int e = std::max(std::ilogb(a), min_exp);
    // nearbyint rounds ties to even in the default rounding mode.
    const float r = std::ldexp(std::nearbyint(std::ldexp(a, mantissa - e)), e - mantissa);
    return std::copysign(std::min(r, limit), x);
}

float peak(const float* x, int n) {
    float m = 0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
    return m;
}

// Smallest power of two >= x, for normal positive x.
float pow2_ceil(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return std::ldexp(1.0f, static_cast<int>(bits >> 23) - 127 + ((bits & 0x7fffff) != 0 ? 1 : 0));
}

template <class Scale>
void quantise(float* x, int n, int group, float limit, float (*round)(float), Scale scale_of_peak) {
    assert(n % group == 0);
    for (float* end = x + n; x != end; x += group) {
        const float s = scale_of_peak(peak(x, group));
        for (int i = 0; i < group; ++i) x[i] = round(std::clamp(x[i] / s, -limit, limit)) * s;
    }
}

}  // namespace

float round_fp8(float x) { return round_minifloat(x, 3, -6, 448.0f); }
float round_fp4(float x) { return round_minifloat(x, 1, 0, 6.0f); }

// The lower bounds on the peak are those of the reference.
void act_quant_fp8(float* x, int n, int group) {
    quantise(x, n, group, 448.0f, round_fp8, [](float p) { return pow2_ceil(std::max(p, 1e-4f) * (1.0f / 448.0f)); });
}
void act_quant_fp4_pow2(float* x, int n, int group) {
    quantise(x, n, group, 6.0f, round_fp4, [](float p) { return pow2_ceil(std::max(p, 6 * 0x1p-126f) * (1.0f / 6.0f)); });
}
void act_quant_fp4_e4m3(float* x, int n, int group) {
    quantise(x, n, group, 6.0f, round_fp4, [](float p) { return round_fp8(std::max(p, 6 * 0x1p-9f) / 6.0f); });
}

// ---- Hyper-connections ----

void hc_coefficients(const float* mixes, const float* scale, const float* base, int hc, int iters, float eps, float* pre,
                     float* post, float* comb) {
    const auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    const auto logit = [&](int at, int part) { return static_cast<double>(mixes[at]) * scale[part] + base[at]; };
    for (int j = 0; j < hc; ++j) {
        pre[j] = static_cast<float>(sigmoid(logit(j, 0)) + eps);
        post[j] = static_cast<float>(2.0 * sigmoid(logit(hc + j, 1)));
    }

    std::vector<double> m(static_cast<std::size_t>(hc) * hc);
    for (int j = 0; j < hc; ++j) {
        double* row = &m[static_cast<std::size_t>(j) * hc];
        for (int k = 0; k < hc; ++k) row[k] = logit(2 * hc + j * hc + k, 2);
        const double top = *std::max_element(row, row + hc);
        double sum = 0;
        for (int k = 0; k < hc; ++k) sum += row[k] = std::exp(row[k] - top);
        for (int k = 0; k < hc; ++k) row[k] = row[k] / sum + eps;
    }
    // Divides each line (row: step 1, next line hc; column: the reverse) by its sum + eps.
    const auto normalise = [&](int step, int next) {
        for (int line = 0; line < hc; ++line) {
            double sum = eps;
            for (int i = 0; i < hc; ++i) sum += m[line * next + i * step];
            for (int i = 0; i < hc; ++i) m[line * next + i * step] /= sum;
        }
    };
    normalise(hc, 1);  // the softmax was the first row pass
    for (int it = 1; it < iters; ++it) {
        normalise(1, hc);
        normalise(hc, 1);
    }
    for (std::size_t i = 0; i < m.size(); ++i) comb[i] = static_cast<float>(m[i]);
}

void hc_collapse(const float* stream, const float* pre, int hc, int dim, float* out) {
    for (int d = 0; d < dim; ++d) {
        double sum = 0;
        for (int j = 0; j < hc; ++j) sum += static_cast<double>(pre[j]) * stream[j * dim + d];
        out[d] = static_cast<float>(sum);
    }
}

void hc_expand(float* stream, const float* y, const float* post, const float* comb, int hc, int dim) {
    std::vector<double> mixed(hc);
    for (int d = 0; d < dim; ++d) {
        for (int k = 0; k < hc; ++k) {
            mixed[k] = static_cast<double>(post[k]) * y[d];
            for (int j = 0; j < hc; ++j) mixed[k] += static_cast<double>(comb[j * hc + k]) * stream[j * dim + d];
        }
        for (int k = 0; k < hc; ++k) stream[k * dim + d] = static_cast<float>(mixed[k]);
    }
}

// ---- Indexer ----

std::vector<std::int32_t> select_top_k(std::span<const float> scores, int k) {
    std::vector<std::int32_t> ids;
    ids.reserve(scores.size());
    for (std::size_t i = 0; i < scores.size(); ++i)
        if (scores[i] > -std::numeric_limits<float>::infinity()) ids.push_back(static_cast<std::int32_t>(i));
    if (ids.size() > static_cast<std::size_t>(k)) {
        std::nth_element(ids.begin(), ids.begin() + k, ids.end(), [&](std::int32_t a, std::int32_t b) {
            return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
        });
        ids.resize(k);
        std::sort(ids.begin(), ids.end());
    }
    return ids;
}

std::vector<std::uint8_t> select_blocks(std::span<const float> scores, int top_blocks, int block_size) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    std::vector<float> best((scores.size() + block_size - 1) / block_size, -inf);
    for (std::size_t i = 0; i < scores.size(); ++i) best[i / block_size] = std::max(best[i / block_size], scores[i]);
    if (!best.empty()) best.back() = inf;
    std::vector<std::uint8_t> keep(best.size(), 0);
    for (std::int32_t b : select_top_k(best, top_blocks)) keep[b] = 1;
    return keep;
}

// ---- Mixture of experts ----

Route route(std::span<const float> logits, const float* bias, int n_active, float scale) {
    const std::size_t n = logits.size();
    std::vector<float> score(n), biased(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = logits[i];
        // softplus(x) = ln(1 + e^x), written so that nothing overflows
        score[i] = static_cast<float>(std::sqrt(std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x)))));
        biased[i] = score[i] + bias[i];
    }
    Route r;
    r.experts.resize(n);
    std::iota(r.experts.begin(), r.experts.end(), 0);
    std::partial_sort(r.experts.begin(), r.experts.begin() + n_active, r.experts.end(), [&](std::int32_t a, std::int32_t b) {
        return biased[a] != biased[b] ? biased[a] > biased[b] : a < b;
    });
    r.experts.resize(n_active);
    // The reference does not normalise a single expert.
    double sum = 1e-20;
    for (std::int32_t e : r.experts) sum += score[e];
    if (n_active == 1) sum = 1;
    for (std::int32_t e : r.experts) r.weights.push_back(static_cast<float>(score[e] / sum * scale));
    return r;
}

void swiglu(const float* gate, const float* up, int n, float limit, float* out) {
    for (int i = 0; i < n; ++i) {
        const double g = limit > 0 ? std::min(gate[i], limit) : gate[i];
        const double u = limit > 0 ? std::clamp(up[i], -limit, limit) : up[i];
        out[i] = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
    }
}

// ---- Engram ----

void engram_rows(const EngramConfig& e, int engram_index, std::span<const std::int32_t> tokens, std::int64_t position,
                 std::uint64_t* rows) {
    const std::uint64_t* mult = &e.multipliers[static_cast<std::size_t>(engram_index) * e.ngram];
    const std::size_t first = static_cast<std::size_t>(engram_index) * e.columns();
    // Before the start of the sequence, the pad token stands in.
    const auto compressed = [&](int back) -> std::uint64_t {
        return e.token_map[position >= back ? static_cast<std::uint32_t>(tokens[position - back]) : e.pad_token];
    };
    std::uint64_t hash = compressed(0) * mult[0];
    std::size_t col = 0;
    for (int back = 1; back < e.ngram; ++back) {
        hash ^= compressed(back) * mult[back];
        for (int h = 0; h < e.heads; ++h, ++col) rows[col] = hash % e.moduli[first + col] + e.offsets[first + col];
    }
}

void engram_apply(float* stream, const float* key, const float* value, const float* weight, int hc, int dim, float eps) {
    for (int j = 0; j < hc; ++j) {
        float* h = stream + static_cast<std::ptrdiff_t>(j) * dim;
        const float* k = key + static_cast<std::ptrdiff_t>(j) * dim;
        const float* w = weight + static_cast<std::ptrdiff_t>(j) * dim;
        double match = 0;
        for (int d = 0; d < dim; ++d) match += static_cast<double>(h[d]) * w[d] * k[d];
        match /= std::sqrt(dot(h, h, dim) / dim + eps) * std::sqrt(dot(k, k, dim) / dim + eps) * std::sqrt(static_cast<double>(dim));
        const double root = std::copysign(std::sqrt(std::max(std::fabs(match), 1e-6)), match);
        const double gate = 1.0 / (1.0 + std::exp(-root));
        for (int d = 0; d < dim; ++d) h[d] = static_cast<float>(h[d] + gate * value[d]);
    }
}

}  // namespace eng::model
