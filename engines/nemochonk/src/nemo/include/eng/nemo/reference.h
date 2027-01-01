// NemoChonk (Mistral 5 Nano): configuration and CPU reference. Written for exactness, not speed: the fast
// version is checked against it.
#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "eng/gguf/model.h"

namespace eng::nemo {

struct Config {
    int n_layers = 0;                 // main layers; the draft layer comes right after them
    int dim = 0, vocab = 0, streams = 0;
    float rms_eps = 0, norm_eps = 0;  // RMS norms; layer norms of the indexer
    int heads = 0, head_dim = 0;      // attention: `heads` queries on one key and one value
    int index_heads = 0, index_dim = 0, index_top_k = 0;
    int groups = 0, key_dim = 0, value_dim = 0, steps = 3, taps = 0;   // recurrent layers
    int experts = 0, active = 0, latent = 0;
    float route_scale = 0;
    bool draft = false;
    std::vector<std::uint8_t> attention;   // per layer, the draft layer included
    std::vector<int> dense_ffn, expert_ffn;   // hidden sizes, 0 = none

    int conv_channels() const { return groups * (key_dim + steps * (key_dim + value_dim)); }
    static Config from_gguf(const gguf::Model& m);   // throws gguf::Error
};

// The state of one sequence. A copy is an independent branch.
struct State {
    struct Layer {
        std::vector<float> conv;      // recurrent: [taps - 1][channels], oldest first
        std::vector<float> memory;    // recurrent: [groups][key_dim][value_dim]
        std::vector<float> k, v, ik;  // attention: [positions][..]
    };
    std::vector<Layer> layers;
};

struct Output {
    std::vector<float> hidden;        // [n][dim], after the last norm
    std::vector<float> logits;        // [n][vocab], or the last position only
};

class Reference {
public:
    // Loads all weights except the experts, which are read at each use. `model` must outlive the object.
    Reference(const gguf::Model& model, int threads = 0);
    ~Reference();
    const Config& config() const;
    State new_state() const;
    Output forward(State& s, std::span<const std::int32_t> tokens, bool all_logits = false);
    // Draft layer: hidden[i] of a position and the token that follows it; logits of the token after that one.
    // Its attention state is in the same State: feed it every position once, in order.
    Output draft(State& s, std::span<const float> hidden, std::span<const std::int32_t> next);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::nemo
