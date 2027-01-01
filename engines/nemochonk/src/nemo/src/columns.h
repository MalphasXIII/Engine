// The second matrix of an expert, 4096 -> 768, kept by columns. Its input is a squared ReLU: about 85 % of it is
// zero, and by columns the zeros are neither read nor multiplied.
//
// Same size as MXFP4 rows. For each block of 32 columns: 768 exponents, then 32 columns of 384 bytes. In a column,
// the byte i of a group of 32 holds rows i (low half) and i + 32 (high half) of 64 rows. Exponents are in the order in which
// the product comes out of the registers.
#pragma once
#include <cstdint>

#include "quant/quant.h"

namespace eng::nemo::columns {

constexpr std::int64_t kRows = 768, kCols = 4096, kGroup = 64;                    // rows are handled 64 at a time
constexpr std::int64_t kRowBytes = kCols / 32 * 17, kBytes = kRows * kRowBytes;

bool supported();                                                                 // AVX-512 BW
void from_rows(const std::uint8_t* rows, std::uint8_t* columns);                  // one expert; columns aligned on 64
void to_rows(const std::uint8_t* columns, std::int64_t group, std::uint8_t* rows);   // 64 rows, group in [0, 12)
void multiply(const std::uint8_t* columns, const quant::ActivationView& x, float* y);   // x >= 0; y [768]

}  // namespace eng::nemo::columns
