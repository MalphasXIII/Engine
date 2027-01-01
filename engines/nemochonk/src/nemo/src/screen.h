// The output matrix in two steps, after CASPEeR (G. Biesse, 2026): a copy of 2 bits per weight sorts the vocabulary on
// the card, then the true weights give the logits of the tokens that can still win. What a token loses in the copy is
// known, so each has its own margin: |lost row| * |h| / sqrt(width), times `sure` for the tail of the errors.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "eng/par/pool.h"

namespace eng::nemo {

class Screen {
public:
    // One row of the copy (WType::S2): 64 weights are 4 words, weight 4 (4 k + s) + b in bits 8 b + 2 s of word k;
    // weight = scale (code - 1.5), the scale ends the row.
    static constexpr std::uint32_t row_bytes(std::uint32_t cols) { return cols / 4 + 4; }
    // rows: Q8_0. Kept, not copied.
    Screen(const std::uint8_t* rows, std::uint32_t count, std::uint32_t cols, par::Pool& pool);
    std::vector<std::uint8_t> copy;                        // for the card; may be released

    float exact(std::uint32_t token, const float* h) const;
    float rough(std::uint32_t token, const float* h) const;   // what the card computes
    // scores: of the copy, for one position. Puts the true logit of every token that may be the best, or less than
    // `below` under it; the others keep the score of the copy, at most best - below. Returns how many are true.
    std::uint32_t settle(float* scores, const float* h, float sure, float below = 0) const;
    // Checks a position by computing everything: largest error in units of the margin above, whether the best was missed,
    // and the largest gap between the card and the same product of the copy here (needs `copy`).
    struct Audit { float worst = 0, spread = 0, card = 0; bool missed = false; };
    Audit audit(const float* scores, const float* h, std::int32_t best, par::Pool& pool) const;

private:
    const std::uint8_t* rows_;
    std::uint32_t count_, cols_;
    std::vector<float> lost_;                              // |row - copy| / sqrt(cols)
};

// The K largest values of a row, in no order.
void largest(const float* x, std::uint32_t n, std::uint32_t k, std::vector<std::pair<float, std::int32_t>>& out);

}  // namespace eng::nemo
