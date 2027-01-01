// The shared weights in VRAM: everything except the experts, the embedding and the Engram table.
#pragma once
#include <vector>

#include "eng/core/backend.h"
#include "eng/gattn/attention.h"
#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/model/config.h"
#include "quant/quant.h"

namespace eng::gmodel {

struct LayerParts {
    gops::HcWeights mix[2];                       // around the attention, around the experts
    std::uint64_t attn_norm = 0, ffn_norm = 0;
    gops::Matrix engram_kv;
    std::uint64_t engram_gate = 0;
    gops::Matrix gate;
    std::uint64_t gate_bias = 0;
    gops::Matrix shared_gate, shared_up, shared_down;
    vk::WType expert_gate{}, expert_up{}, expert_down{};
};

class Weights {
public:
    static std::uint64_t vram_bytes(const gguf::Model& file, const model::Config& cfg);
    // Throws core::Error.
    Weights(vk::Device& device, io::IoEngine& io, const gguf::Model& file, const model::Config& cfg, const core::Progress& progress);

    std::vector<gattn::LayerWeights> attention;
    std::vector<LayerParts> layers;
    std::uint64_t out_norm = 0;
    gops::Matrix head;
    std::vector<std::uint8_t> embedding;          // rows as in the file, in RAM
    std::uint64_t embedding_row = 0;
    quant::Type embedding_type{};

private:
    std::vector<vk::Buffer> buffers_;
};

}  // namespace eng::gmodel
