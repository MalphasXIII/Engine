// Weight-free operations of the model, for one position. Public so that GPU kernels can be compared
// with them one by one.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "eng/model/config.h"

namespace eng::model {

// out[i] = weight[i] * x[i] / sqrt(mean(x^2) + eps). In place is allowed.
void rms_norm(const float* x, const float* weight, int n, float eps, float* out);

// ---- Rotary embedding ----------------------------------------------------------------------
// Rotates adjacent pairs (x[2k], x[2k+1]) by position * freq[k].
class Rope {
public:
    Rope() = default;
    // original_ctx = 0 disables YaRN.
    Rope(int dim, float base, int original_ctx, float factor, float beta_fast, float beta_slow);
    const std::vector<float>& freqs() const { return freq_; }
    // `x` points at the first rotated element, not at the start of the head.
    void apply(float* x, std::int64_t position, bool inverse = false) const;

private:
    std::vector<float> freq_;
};

// ---- Activation quantisation of the DeepSeek reference (see README.md) -----------------------
float round_fp8(float x);  // nearest float8 e4m3fn, ties to even, |x| <= 448
float round_fp4(float x);  // nearest float4 e2m1fn, ties to even, |x| <= 6
// Quantise and dequantise in place, one scale per `group` elements. n must be a multiple of group.
void act_quant_fp8(float* x, int n, int group = 32);       // power-of-two scale
void act_quant_fp4_pow2(float* x, int n, int group = 32);  // power-of-two scale: index queries and keys
void act_quant_fp4_e4m3(float* x, int n, int group = 16);  // e4m3 scale: compressed KV

// ---- Hyper-connections ---------------------------------------------------------------------
// mixes and base: (2 + hc) * hc values, laid out as pre[hc], post[hc], comb[hc][hc]. scale: 3 values.
// comb is made (nearly) doubly stochastic by `iters` rounds of row then column normalisation.
void hc_coefficients(const float* mixes, const float* scale, const float* base, int hc, int iters, float eps, float* pre,
                     float* post, float* comb);
// out[d] = sum_j pre[j] * stream[j][d]
void hc_collapse(const float* stream, const float* pre, int hc, int dim, float* out);
// stream[k][d] = post[k] * y[d] + sum_j comb[j][k] * stream[j][d]. Mind the index order: the old
// copy j selects the ROW of comb.
void hc_expand(float* stream, const float* y, const float* post, const float* comb, int hc, int dim);

// ---- Indexer -------------------------------------------------------------------------------
// The k highest scores, returned in ascending position order. Ties go to the lower position (the
// reference leaves them unspecified). Positions scored -infinity are never returned.
std::vector<std::int32_t> select_top_k(std::span<const float> scores, int k);
// Level one: one flag per block of block_size positions (the last may be partial). `scores` holds the
// positions visible to the query. The last block is always kept, the others compete on their maximum.
std::vector<std::uint8_t> select_blocks(std::span<const float> scores, int top_blocks, int block_size);

// ---- Mixture of experts --------------------------------------------------------------------
struct Route {
    std::vector<std::int32_t> experts;  // decreasing biased score
    std::vector<float> weights;         // sum to `scale`
};
// logits: gate output. The bias takes part in the selection only.
Route route(std::span<const float> logits, const float* bias, int n_active, float scale);
// out[i] = silu(min(gate, limit)) * clamp(up, -limit, limit); limit 0 disables the clamps.
void swiglu(const float* gate, const float* up, int n, float limit, float* out);

// ---- Engram --------------------------------------------------------------------------------
// Table rows of the n-grams ending at `position`, columns() of them. `tokens` holds the sequence at
// least up to `position`. `engram_index` counts engram layers, not model layers.
void engram_rows(const EngramConfig& e, int engram_index, std::span<const std::int32_t> tokens, std::int64_t position,
                 std::uint64_t* rows);
// Adds the gated value to every copy of the stream. key and weight: [hc][dim], value: [dim].
void engram_apply(float* stream, const float* key, const float* value, const float* weight, int hc, int dim, float eps);

}  // namespace eng::model
