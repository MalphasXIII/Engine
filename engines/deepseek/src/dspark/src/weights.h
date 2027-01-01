// The weights of the draft model: experts in RAM, the rest in VRAM.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "eng/core/backend.h"
#include "eng/gguf/model.h"
#include "eng/gmodel/gpu_model.h"
#include "eng/io/io.h"
#include "eng/model/sources.h"

namespace eng::dspark {

inline constexpr int kLayers = 3, kDim = 5120, kHc = 4, kFfn = 2304, kExperts = 128, kActive = 3, kBlock = 5, kRank = 1280, kLow = 8192;
inline constexpr int kHeads = 64, kWidth = 512, kMarkov = 256, kWindow = 128;

[[noreturn]] void fail(std::int32_t code, const std::string& m);
void must(const vk::Status& s, const char* what);
template <class T>
T must(vk::Result<T> r, const char* what) {
    must(r.status(), what);
    return std::move(*r);
}

struct Layer {
    gops::HcWeights mix[2];
    std::uint64_t attn_norm = 0, ffn_norm = 0, q_norm = 0, kv_norm = 0, sink = 0;
    gops::Matrix q_a, q_b, kv, o_a, o_b, gate, shared_gate, shared_up, shared_down;
    std::vector<float> gate_bias;
    model::WeightSlice gate_experts, up_experts, down_experts;   // of expert 0; the others follow
};

// Pages straight from the system: the disk writes into them without a copy.
class Pages {
public:
    Pages() = default;
    explicit Pages(std::uint64_t bytes);          // throws core::Error
    Pages(Pages&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Pages& operator=(Pages&&) = delete;
    ~Pages();
    std::byte* data() const { return p_; }

private:
    std::byte* p_ = nullptr;
};

class Weights {
public:
    // Checks the whole file too. Throws core::Error.
    static std::uint64_t vram_bytes(const gguf::Model& file, bool compact);
    static std::uint64_t ram_bytes(const gguf::Model& file);
    Weights(vk::Device& device, io::IoEngine& io, par::Pool& pool, const gguf::Model& file, std::int64_t vocab, bool compact, const core::Progress& progress);

    Layer layers[kLayers];
    gops::Matrix join, markov_out;                // fc, markov_w2
    std::uint64_t join_norm = 0, out_norm = 0;
    std::vector<std::uint8_t> markov_in;          // markov_w1, BF16 rows
    std::vector<float> confidence;                // conf_proj
    std::uint64_t expert_bytes[3] = {};           // gate, up, down of one expert
    core::Token mask = 0;
    double conversion_error = 0;

private:
    std::vector<vk::Buffer> buffers_;
    std::vector<Pages> experts_;
};

}  // namespace eng::dspark
