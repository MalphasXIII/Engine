#include "eng/model/config.h"

#include <algorithm>
#include <limits>
#include <string>

namespace eng::model {

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw gguf::Error("deepseek41 config: " + what);
}

int positive(const gguf::Model& m, const char* key) {
    const std::uint64_t v = m.hparam(key).as_uint();
    require(v > 0 && v <= std::uint64_t{std::numeric_limits<int>::max()}, std::string(key) + " is out of range");
    return static_cast<int>(v);
}

float real(const gguf::Model& m, const char* key) { return static_cast<float>(m.hparam(key).as_float()); }

template <class T>
std::vector<T> integers(const gguf::Model& m, const char* key) {
    std::vector<T> out;
    for (std::int64_t v : m.hparam(key).as_int_array()) {
        require(v >= 0 && static_cast<std::uint64_t>(v) <= static_cast<std::uint64_t>(std::numeric_limits<T>::max()),
                std::string(key) + " is out of range");
        out.push_back(static_cast<T>(v));
    }
    return out;
}

std::vector<float> reals(const gguf::Model& m, const char* key) {
    std::vector<float> out;
    for (double v : m.hparam(key).as_float_array()) out.push_back(static_cast<float>(v));
    return out;
}

bool contains(const std::vector<int>& v, int x) { return std::find(v.begin(), v.end(), x) != v.end(); }

EngramConfig read_engram(const gguf::Model& m, const Config& c) {
    EngramConfig e;
    if (!m.metadata().contains(m.arch() + ".ple.layers")) return e;
    e.layers = integers<int>(m, "ple.layers");
    e.ngram = positive(m, "ple.ngram_size");
    e.heads = positive(m, "ple.heads_per_ngram");
    e.head_dim = positive(m, "embedding_length_per_layer_input");
    e.multipliers = integers<std::uint64_t>(m, "ple.layer_multipliers");
    e.moduli = integers<std::uint64_t>(m, "ple.head_vocab_sizes");
    e.offsets = integers<std::uint64_t>(m, "ple.head_offsets");
    e.token_map = integers<std::uint32_t>(m, "engram.token_map");
    e.pad_token = static_cast<std::uint32_t>(positive(m, "engram.pad_token_id"));

    const std::size_t n = e.layers.size();
    require(e.ngram >= 2, "engram n-gram size must be at least 2");
    const std::size_t cols = static_cast<std::size_t>(e.columns());
    require(e.multipliers.size() == n * e.ngram && e.moduli.size() == n * cols && e.offsets.size() == n * cols,
            "engram hash tables do not match the number of layers and heads");
    require(e.token_map.size() == static_cast<std::size_t>(c.vocab), "engram token map does not cover the vocabulary");
    require(e.pad_token < e.token_map.size(), "engram pad token is out of range");
    require(std::is_sorted(e.layers.begin(), e.layers.end()) && (n == 0 || e.layers.back() < c.n_layers), "bad engram layers");
    require(!std::count(e.moduli.begin(), e.moduli.end(), 0u), "engram modulus is zero");
    return e;
}

}  // namespace

int Config::engram_index(int layer) const {
    const auto it = std::find(engram.layers.begin(), engram.layers.end(), layer);
    return it == engram.layers.end() ? -1 : static_cast<int>(it - engram.layers.begin());
}

Config Config::from_gguf(const gguf::Model& m) {
    require(m.arch() == "deepseek41", "unsupported architecture " + m.arch());
    Config c;
    c.n_layers = positive(m, "block_count");
    c.dim = positive(m, "embedding_length");
    const gguf::Tensor& embd = m.at("token_embd.weight");
    require(embd.dims.size() == 2, "token_embd.weight is not a matrix");
    c.vocab = static_cast<int>(embd.dims[1]);
    c.norm_eps = real(m, "attention.layer_norm_rms_epsilon");

    c.n_heads = positive(m, "attention.head_count");
    c.head_dim = positive(m, "attention.key_length");
    c.rope_dim = positive(m, "rope.dimension_count");
    c.q_rank = positive(m, "attention.q_lora_rank");
    c.o_groups = positive(m, "attention.output_group_count");
    c.o_rank = positive(m, "attention.output_lora_rank");
    c.window = positive(m, "attention.sliding_window");
    require(c.rope_dim % 2 == 0 && c.rope_dim <= c.head_dim, "bad rope dimension");
    require(c.n_heads % c.o_groups == 0, "heads are not divisible by the output groups");

    c.index_heads = positive(m, "attention.indexer.head_count");
    c.index_head_dim = positive(m, "attention.indexer.key_length");
    c.index_top_k = positive(m, "attention.indexer.top_k");
    require(c.rope_dim <= c.index_head_dim, "index keys are shorter than the rope dimension");

    // The array also covers the draft layers, which are not part of this model.
    c.ratio = integers<int>(m, "attention.compress_ratios");
    require(c.ratio.size() >= static_cast<std::size_t>(c.n_layers), "compress_ratios is too short");
    c.ratio.resize(c.n_layers);
    const auto kv = integers<int>(m, "attention.kv_source_layers");
    const auto index = integers<int>(m, "attention.indexer.source_layers");
    c.kv_source.assign(c.n_layers, -1);
    c.index_source.assign(c.n_layers, -1);
    int last_kv = -1, last_index = -1;
    for (int l = 0; l < c.n_layers; ++l) {
        if (contains(kv, l)) last_kv = l;
        if (contains(index, l)) last_index = l;
        if (c.ratio[l] == 0) {
            require(last_kv != l && last_index != l, "a source layer has compress ratio 0");
            continue;
        }
        require(last_kv >= 0 && last_index >= last_kv && c.ratio[last_kv] == c.ratio[l],
                "layer " + std::to_string(l) + " has no matching KV and index sources");
        c.kv_source[l] = last_kv;
        c.index_source[l] = last_index;
    }
    if (m.metadata().contains(m.arch() + ".attention.indexer.candidate_source_layer")) {
        c.candidate_source = positive(m, "attention.indexer.candidate_source_layer");
        c.candidate_blocks = positive(m, "attention.indexer.candidate_top_k_blocks");
        c.candidate_block_size = positive(m, "attention.indexer.candidate_block_size");
        require(c.candidate_source < c.n_layers && c.is_index_source(c.candidate_source), "bad candidate source layer");
        for (int l = c.candidate_source; l < c.n_layers; ++l)
            require(!c.is_index_source(l) || c.kv_source[l] == c.kv_source[c.candidate_source],
                    "candidates are used with another compressed KV");
    }

    c.rope_base = real(m, "rope.freq_base");
    c.compress_rope_base = real(m, "attention.compress_rope_freq_base");
    require(m.hparam("rope.scaling.type").as_string() == "yarn", "rope scaling is not yarn");
    c.yarn_factor = real(m, "rope.scaling.factor");
    c.yarn_original_ctx = positive(m, "rope.scaling.original_context_length");
    c.yarn_beta_fast = real(m, "rope.scaling.yarn_beta_fast");
    c.yarn_beta_slow = real(m, "rope.scaling.yarn_beta_slow");

    c.hc = positive(m, "hyper_connection.count");
    c.sinkhorn_iters = positive(m, "hyper_connection.sinkhorn_iterations");
    c.hc_eps = real(m, "hyper_connection.epsilon");

    c.n_experts = positive(m, "expert_count");
    c.n_active = positive(m, "expert_used_count");
    c.ffn_dim = positive(m, "expert_feed_forward_length");
    c.route_scale = real(m, "expert_weights_scale");
    require(c.n_active <= c.n_experts, "more active experts than experts");
    require(m.hparam("expert_gating_func").as_uint() == 4, "the gate is not sqrt-softplus");
    require(m.hparam("expert_weights_norm").as_bool(), "gate weights are not normalised");
    require(m.hparam("expert_shared_count").as_uint() == 1, "exactly one shared expert is supported");
    c.clamp_expert = reals(m, "swiglu_clamp_exp");
    c.clamp_shared = reals(m, "swiglu_clamp_shexp");
    require(std::min(c.clamp_expert.size(), c.clamp_shared.size()) >= static_cast<std::size_t>(c.n_layers),
            "swiglu clamps are missing for some layers");

    c.engram = read_engram(m, c);
    return c;
}

}  // namespace eng::model
