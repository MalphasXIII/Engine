// A tiny random deepseek41 model written as a GGUF file, small enough to test every path: both compress
// ratios, several KV and index sources, candidates, two Engram layers.
#pragma once
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "gguf_builder.h"

struct Synthetic {
    // Shape. Widths are multiples of 32, the largest group of the activation quantisation.
    int layers = 9, dim = 64, vocab = 50, heads = 4, head_dim = 32, rope_dim = 8, q_rank = 32, o_groups = 2, o_rank = 32, window = 8;
    std::vector<std::uint32_t> ratios = {0, 0, 2, 2, 2, 2, 1, 1, 1}, kv_sources = {2, 4, 6}, index_sources = {2, 4, 6, 7, 8};
    int index_heads = 2, index_dim = 32, top_k = 5, candidate_source = 6, candidate_blocks = 3, block_size = 2;
    int hc = 4, sinkhorn = 20, experts = 8, active = 3, ffn = 32;
    float clamp = 0.5f;  // low enough to act on random weights
    float rope_base = 100, compress_base = 400, yarn_factor = 16, beta_fast = 32, beta_slow = 1;
    int yarn_ctx = 1024;
    std::vector<std::uint32_t> engram_layers = {1, 4};
    int ngram = 4, ngram_heads = 2, engram_dim = 32, pad_token = 2;
    std::vector<std::uint64_t> multipliers = {76632096046245, 4839876093313, 35959672319349, 73987337458391,
                                              67716810739261, 51510806800915, 30921347202721, 82619226485591};
    std::vector<std::uint64_t> moduli = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};
    std::vector<std::uint32_t> token_map;
    bool bf16 = true;  // store most matrices in BF16 rather than F32
    bool q1_experts = false, bf16_router = false;  // what the GPU kernels read

    std::map<std::string, std::vector<float>> tensors;  // values as stored in the file

    void write(const std::filesystem::path& file) {
        using VT = eng::gguf::ValueType;
        GgufBuilder b;
        const std::string a = "deepseek41.";
        const auto u = [&](const char* k, int v) { b.u32(a + k, static_cast<std::uint32_t>(v)); };
        const auto f = [&](const char* k, float v) { b.kv(a + k, VT::F32, v); };
        b.str("general.architecture", "deepseek41");
        u("block_count", layers), u("context_length", 4096), u("embedding_length", dim), u("vocab_size", vocab);
        b.str("tokenizer.ggml.model", "no_vocab");
        u("attention.head_count", heads), u("attention.head_count_kv", 1);
        u("attention.key_length", head_dim), u("attention.value_length", head_dim), u("rope.dimension_count", rope_dim);
        u("attention.q_lora_rank", q_rank), u("attention.sliding_window", window);
        u("attention.output_group_count", o_groups), u("attention.output_lora_rank", o_rank);
        f("attention.layer_norm_rms_epsilon", 1e-20f);
        b.str(a + "rope.scaling.type", "yarn");
        f("rope.freq_base", rope_base), f("attention.compress_rope_freq_base", compress_base), f("rope.scaling.factor", yarn_factor);
        u("rope.scaling.original_context_length", yarn_ctx);
        f("rope.scaling.yarn_beta_fast", beta_fast), f("rope.scaling.yarn_beta_slow", beta_slow);
        u("expert_count", experts), u("expert_used_count", active), u("expert_gating_func", 4), u("expert_feed_forward_length", ffn);
        u("expert_shared_count", 1), f("expert_weights_scale", 1.5f), b.kv(a + "expert_weights_norm", VT::Bool, std::uint8_t{1});
        const std::vector<float> clamps(layers, clamp);
        b.array(a + "swiglu_clamp_exp", VT::F32, clamps), b.array(a + "swiglu_clamp_shexp", VT::F32, clamps);
        u("attention.indexer.head_count", index_heads), u("attention.indexer.key_length", index_dim), u("attention.indexer.top_k", top_k);
        b.array(a + "attention.compress_ratios", VT::U32, ratios);
        b.array(a + "attention.kv_source_layers", VT::U32, kv_sources);
        b.array(a + "attention.indexer.source_layers", VT::U32, index_sources);
        b.kv(a + "attention.indexer.candidate_source_layer", VT::I32, static_cast<std::int32_t>(candidate_source)), u("attention.indexer.candidate_top_k_blocks", candidate_blocks);
        u("attention.indexer.candidate_block_size", block_size);
        u("hyper_connection.count", hc), u("hyper_connection.sinkhorn_iterations", sinkhorn), f("hyper_connection.epsilon", 1e-6f);
        u("hash_layer_count", 0);
        std::vector<std::uint64_t> offsets;
        std::uint64_t rows = 0;
        for (std::uint64_t m : moduli) offsets.push_back(rows), rows += m;
        for (int t = 0; t < vocab; ++t) token_map.push_back(static_cast<std::uint32_t>(t * 7 % 40));
        b.array(a + "ple.layers", VT::U32, engram_layers), b.array(a + "engram.token_map", VT::U32, token_map);
        u("ple.ngram_size", ngram), u("ple.heads_per_ngram", ngram_heads), u("embedding_length_per_layer_input", engram_dim);
        b.array(a + "ple.layer_multipliers", VT::U64, multipliers);
        b.array(a + "ple.head_vocab_sizes", VT::U64, moduli), b.array(a + "ple.head_offsets", VT::U64, offsets);
        u("engram.pad_token_id", pad_token);

        // Tensors: normal values around `centre`; BF16 when asked, F32 otherwise.
        std::string data;
        std::mt19937 rng(1);
        const auto add = [&](const std::string& name, std::vector<std::uint64_t> dims, float centre, float spread, bool half = false) {
            half = half && bf16;
            b.tensor(name, dims, half ? 30u : 0u, data.size());
            std::uint64_t n = 1;
            for (std::uint64_t d : dims) n *= d;
            std::vector<float>& v = tensors[name];
            std::normal_distribution<float> normal(centre, spread);
            for (std::uint64_t i = 0; i < n; ++i) {
                float x = normal(rng);
                std::uint32_t bits;
                std::memcpy(&bits, &x, 4);
                if (half) {
                    bits &= 0xffff0000u;
                    std::memcpy(&x, &bits, 4);
                    GgufBuilder::put(data, static_cast<std::uint16_t>(bits >> 16));
                } else {
                    GgufBuilder::put(data, x);
                }
                v.push_back(x);
            }
            while (data.size() % 32) data += '\0';
        };
        // Random signs, one scale per 128 weights (Q1_0): what both the GPU and the CPU experts read.
        const auto add_q1 = [&](const std::string& name, std::vector<std::uint64_t> dims, float spread) {
            b.tensor(name, dims, 41u, data.size());
            std::uint64_t n = 1;
            for (std::uint64_t d : dims) n *= d;
            const int e = std::ilogb(spread);
            for (std::uint64_t i = 0; i < n; i += 128) {
                GgufBuilder::put(data, static_cast<std::uint16_t>((e + 15) << 10 | (rng() & 1023)));
                for (int k = 0; k < 4; ++k) GgufBuilder::put(data, static_cast<std::uint32_t>(rng()));
            }
            while (data.size() % 32) data += '\0';
        };
        // `wide` rows of `cols` columns that keep the size of a vector about constant.
        const auto linear = [&](const std::string& name, int out, int cols, bool half = true) {
            add(name, {static_cast<std::uint64_t>(cols), static_cast<std::uint64_t>(out)}, 0, 1 / std::sqrt(static_cast<float>(cols)), half);
        };
        const auto vec = [&](const std::string& name, int n, float centre, float spread) { add(name, {static_cast<std::uint64_t>(n)}, centre, spread); };
        add("token_embd.weight", {static_cast<std::uint64_t>(dim), static_cast<std::uint64_t>(vocab)}, 0, 1, true);
        vec("output_norm.weight", dim, 1, 0.2f);
        add("output.weight", {static_cast<std::uint64_t>(dim), static_cast<std::uint64_t>(vocab)}, 0, 0.3f, true);
        add("per_layer_token_embd.weight", {static_cast<std::uint64_t>(engram_dim), rows}, 0, 1, true);
        const auto has = [](const std::vector<std::uint32_t>& v, int x) { return std::find(v.begin(), v.end(), static_cast<std::uint32_t>(x)) != v.end(); };
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const int mixes = (2 + hc) * hc;
            for (const char* s : {"hc_attn_", "hc_ffn_"}) {
                add(p + s + "fn.weight", {static_cast<std::uint64_t>(hc * dim), static_cast<std::uint64_t>(mixes)}, 0, 0.1f);
                vec(p + s + "base.weight", mixes, 0, 1);
                vec(p + s + "scale.weight", 3, 1, 0.3f);
            }
            vec(p + "attn_norm.weight", dim, 1, 0.2f), vec(p + "ffn_norm.weight", dim, 1, 0.2f);
            linear(p + "attn_q_a.weight", q_rank, dim), vec(p + "attn_q_a_norm.weight", q_rank, 1.5f, 0.2f);
            linear(p + "attn_q_b.weight", heads * head_dim, q_rank);
            linear(p + "attn_kv.weight", head_dim, dim), vec(p + "attn_kv_a_norm.weight", head_dim, 1.5f, 0.2f);
            vec(p + "attn_sinks.weight", heads, 0, 1);
            const int width = heads / o_groups * head_dim;
            add(p + "attn_output_a.weight", {static_cast<std::uint64_t>(width), static_cast<std::uint64_t>(o_rank), static_cast<std::uint64_t>(o_groups)}, 0,
                1 / std::sqrt(static_cast<float>(width)), true);
            linear(p + "attn_output_b.weight", dim, o_groups * o_rank);
            if (has(kv_sources, l)) {
                linear(p + "attn_compressor_kv.weight", head_dim, dim), vec(p + "attn_compressor_norm.weight", head_dim, 1.5f, 0.2f);
                if (ratios[l] > 1) linear(p + "attn_compressor_gate.weight", head_dim, dim);
                linear(p + "indexer.attn_k.weight", index_dim, head_dim), vec(p + "indexer.k_norm.weight", index_dim, 1, 0.2f);
            }
            if (has(index_sources, l)) {
                linear(p + "indexer.attn_q_b.weight", index_heads * index_dim, q_rank), linear(p + "indexer.proj.weight", index_heads, dim);
            }
            if (has(engram_layers, l)) {
                linear(p + "engram_kv.weight", (hc + 1) * dim, (ngram - 1) * ngram_heads * engram_dim);
                add(p + "engram_gate.weight", {static_cast<std::uint64_t>(dim), static_cast<std::uint64_t>(hc)}, 0.5f, 1);
            }
            linear(p + "ffn_gate_inp.weight", experts, dim, bf16_router);
            vec(p + "exp_probs_b.bias", experts, 0, 0.3f), vec(p + "exp_probs_b_vl.bias", experts, 0, 3);
            linear(p + "ffn_gate_shexp.weight", ffn, dim), linear(p + "ffn_up_shexp.weight", ffn, dim), linear(p + "ffn_down_shexp.weight", dim, ffn);
            const std::uint64_t D = dim, F = ffn, E = experts;
            const float s = 1 / std::sqrt(static_cast<float>(dim));
            const auto expert = [&](const char* name, std::vector<std::uint64_t> dims) {
                if (q1_experts) add_q1(p + name, dims, 1.5f * s); else add(p + name, dims, 0, 1.5f * s, true);
            };
            expert("ffn_gate_exps.weight", {D, F, E}), expert("ffn_up_exps.weight", {D, F, E}), expert("ffn_down_exps.weight", {F, D, E});
        }
        const std::string head = b.build();
        std::ofstream out(file, std::ios::binary);
        out.write(head.data(), static_cast<std::streamsize>(head.size()));
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
};
