// Shape of a DeepSeek-V4.1 text model, read from GGUF metadata.
#pragma once
#include <cstdint>
#include <vector>

#include "eng/gguf/model.h"

namespace eng::model {

struct EngramConfig {
    std::vector<int> layers;                 // ascending
    int ngram = 0;                           // longest n-gram; orders 2..ngram are hashed
    int heads = 0;                           // buckets per order
    int head_dim = 0;                        // floats per table row
    std::vector<std::uint64_t> multipliers;  // [layer][ngram]
    std::vector<std::uint64_t> moduli;       // [layer][columns()]
    std::vector<std::uint64_t> offsets;      // [layer][columns()], rows of the single concatenated table
    std::vector<std::uint32_t> token_map;    // token id -> compressed id
    std::uint32_t pad_token = 0;             // a token id, not a compressed id

    int columns() const { return (ngram - 1) * heads; }
};

struct Config {
    int n_layers = 0;
    int dim = 0;
    int vocab = 0;
    float norm_eps = 0;

    // Attention
    int n_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;  // the last rope_dim elements of each head are rotated
    int q_rank = 0;
    int o_groups = 0;
    int o_rank = 0;
    int window = 0;  // positions seen by the sliding window, the current one included

    // Compressed KV
    std::vector<int> ratio;         // per layer: 0 = window only
    std::vector<int> kv_source;     // per layer: layer whose compressed KV it reads, -1 if ratio is 0
    std::vector<int> index_source;  // per layer: layer whose selection it uses, -1 if ratio is 0
    int index_heads = 0;
    int index_head_dim = 0;
    int index_top_k = 0;
    int candidate_source = -1;  // -1: no two-level selection
    int candidate_blocks = 0;
    int candidate_block_size = 0;

    // RoPE: layers with ratio 0 use rope_base alone, the others compress_rope_base with YaRN
    float rope_base = 0;
    float compress_rope_base = 0;
    float yarn_factor = 1;
    int yarn_original_ctx = 0;
    float yarn_beta_fast = 0;
    float yarn_beta_slow = 0;

    // Hyper-connections
    int hc = 0;
    int sinkhorn_iters = 0;
    float hc_eps = 0;

    // MoE
    int n_experts = 0;
    int n_active = 0;
    int ffn_dim = 0;
    float route_scale = 1;
    std::vector<float> clamp_expert, clamp_shared;  // per layer, 0 = none

    EngramConfig engram;

    bool is_kv_source(int layer) const { return kv_source[layer] == layer; }
    bool is_index_source(int layer) const { return index_source[layer] == layer; }
    int engram_index(int layer) const;  // position in engram.layers, -1 if none

    // Throws gguf::Error when a key is missing or the values are inconsistent.
    static Config from_gguf(const gguf::Model& m);
};

}  // namespace eng::model
