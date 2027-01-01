// GGUF tensor type ids and their block layout.
#pragma once
#include <cstdint>
#include <optional>
#include <span>

namespace eng::gguf {

// Numeric values are fixed by the file format.
enum class Type : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28,
    IQ1_M = 29, BF16 = 30, TQ1_0 = 34, TQ2_0 = 35,
    MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, F8_E4M3 = 43,
};

struct TypeTraits {
    Type type;
    const char* name;
    std::uint32_t block_elems;  // elements along dim 0 stored in one block
    std::uint32_t block_bytes;
};

// nullptr when the id is unknown to this engine.
const TypeTraits* type_traits(std::uint32_t id) noexcept;
inline const TypeTraits* type_traits(Type t) noexcept { return type_traits(static_cast<std::uint32_t>(t)); }
const char* type_name(Type t) noexcept;

// Byte size of a tensor. Empty when the type is unknown, a dim is zero, dim 0 is not a
// whole number of blocks, or the size does not fit in 64 bits.
std::optional<std::uint64_t> tensor_bytes(Type t, std::span<const std::uint64_t> dims) noexcept;

// Overflow-checked arithmetic, empty on overflow.
std::optional<std::uint64_t> checked_add(std::uint64_t a, std::uint64_t b) noexcept;
std::optional<std::uint64_t> checked_mul(std::uint64_t a, std::uint64_t b) noexcept;

}  // namespace eng::gguf
