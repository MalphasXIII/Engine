// DFlash 2: a few layers that propose the next tokens in one pass, from the inner rows of the model.
// Causal: rows of a block only see the rows before them, so a short block gives the first proposals of a long one.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "eng/gops/dense.h"

namespace eng::nemo {

class DFlash {
public:
    static constexpr std::uint32_t kFeatures = 5, kRows = 8, kChoices = 32, kRank = 256;
    static constexpr std::uint32_t kMaxRows = 16, kFinalTap = 40;

    // What config.json, next to the weights, says of a drafter. The defaults are those of tlwu's.
    struct Shape {
        std::uint32_t layers = 5, heads = 16, key_heads = 2, ffn = 6144, window = 2048, conv = 2, block = 16, choices = 32;
        bool causal = true;
        bool anchor = false;               // the row of the last token proposes too
        bool raw = false;                  // reads the mixer inputs before their norm
        std::uint32_t turned = ~0u;        // layers whose queries and keys are rotated by the position, one bit each
        std::int32_t mask = 999;
        float eps = 1e-6f, cap = 0;        // cap: soft ceiling of the scores before the choice between candidates, 0 = none
        std::array<std::uint32_t, kFeatures> taps{3, 12, 22, 32, kFinalTap};   // blocks of the model whose mixer input is read; kFinalTap: the final hidden row
        float cut = 0.35f;                 // a proposal goes on while its whole chance is over this: the fastest, measured
        std::vector<float> mask_row;       // instead of the embedding of `mask`; empty = none
    };
    static Shape shape_of(const std::filesystem::path& weights);

    // `products` must allow 130 products per command buffer. exact: weights kept in BF16 instead of Q8_0.
    DFlash(const std::filesystem::path& file, const Shape& shape, vk::Kernels& kernels, gops::DenseRunner& products, bool exact);
    ~DFlash();

    // features [n][5][dim] of positions first, first + 1, ...
    void read(vk::Cmd& c, std::uint64_t features, std::uint32_t first, std::uint32_t n);
    // The products of read() take a frame of the product runner; at most this many positions per command buffer.
    static constexpr std::uint32_t kReads = 8;
    // embeddings [rows][dim]: the last token, at position `at`, then masks. Returns the address of the hidden
    // rows [rows][dim]; projected: [rows][kRank], for rescore(). Causal: 8 rows at most, and more: they follow the 8 of
    // the last call in the same block. Else the whole block, always.
    std::uint64_t block(vk::Cmd& c, std::uint64_t embeddings, std::uint32_t at, std::uint32_t rows, std::uint64_t projected, bool more = false);

    // What it remembers of the positions read, to be saved and put back.
    const Shape& shape() const;
    std::uint64_t bytes() const;           // of video memory
    vk::Buffer& memory();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> remembered() const;   // offset, bytes

    // Adds to the logits of the candidates of a row what following `before` is worth.
    void rescore(std::int32_t before, const float* projected, std::span<const std::int32_t> tokens, float* logits) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::nemo
