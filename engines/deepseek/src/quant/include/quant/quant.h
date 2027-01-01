// eng_quant: weight formats, reference decoders and CPU matrix-vector kernels.
// Everything is little-endian, as in GGUF files.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace eng::quant {

// Values are the tensor type ids stored in GGUF files (not the "file type" numbers).
enum class Type : uint32_t {
    F32 = 0,
    Q8_0 = 8,
    Q5_K = 13,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ2_S = 22,
    IQ1_M = 29,
    BF16 = 30,
    MXFP4 = 39,
    Q1_0 = 41,
};

struct TypeTraits {
    Type id;
    const char* name;
    int64_t block_elems;
    int64_t block_bytes;
};

// All supported types, `count` entries.
const TypeTraits* all_types(size_t& count);
// nullptr if the id is not supported.
const TypeTraits* type_traits(Type t);
const TypeTraits* type_traits(uint32_t gguf_id);
// Bytes of n consecutive elements; -1 if unsupported or n is not a whole number of blocks.
int64_t row_bytes(Type t, int64_t n);

// IEEE binary16 -> binary32, exact for every input (NaNs are made quiet).
float half_to_float(uint16_t h);

// Scalar reference decoder. `src` needs no alignment.
// Returns false (dst untouched) if the type is unsupported or n is not a whole number of blocks.
bool decode_row(Type t, const void* src, float* dst, int64_t n);

// Reference y = W x. W is `rows` consecutive rows of `cols` elements.
// Each row is decoded, then dotted; products are accumulated in double and rounded once,
// so the summation order does not matter for comparisons.
bool matvec_ref(Type t, const void* w, int64_t rows, int64_t cols, const float* x, float* y);

// Codebooks of the IQ1 and IQ2 formats, for kernels outside this library (data in
// src/codebooks_ggml.cpp). Element j of an entry is byte j of the little-endian word.
namespace detail {
extern const uint64_t iq1_grid[2048];     // 8 int8 values in {-1, 0, 1}
extern const uint64_t iq2xxs_grid[256];   // 8 uint8 values in {8, 25, 43}
extern const uint64_t iq2xs_grid[512];
}  // namespace detail
using detail::iq1_grid;
using detail::iq2xs_grid;
using detail::iq2xxs_grid;

// ---------------------------------------------------------------------------------------------
// int8 activations
//
// The vector is cut into groups of 128 consecutive elements. In each group
//     scale = max|x| / 127,   a[i] = round_to_nearest_even(x[i] / scale)  in [-127, 127],
// and x[i] is approximated by scale * a[i] (scale = 0, a = 0 for an all-zero group).
// Symmetric, no zero point; -128 never occurs. Inputs must be finite.
// ---------------------------------------------------------------------------------------------
constexpr int64_t kActGroup = 128;

struct ActivationView {
    int64_t n;            // multiple of 128
    const int8_t* a;      // n     quantized values
    const uint8_t* neg;   // n     128 - a
    const float* scale;   // n/128 scale of each group
    const float* sum32;   // n/32  scale * (sum of 32 consecutive a)
    const float* sum8;    // n/8   scale * (sum of 8 consecutive a)
    // Lookup tables for the Q1_0 AVX-512 kernel, nullptr if not requested. For every 4
    // consecutive a and every 4-bit code c: t = 508 + sum over i of (bit i of c ? a[i] : -a[i]),
    // in 0..1016, stored as 16 bytes t & 31 followed by 16 bytes t >> 5.
    const uint8_t* lut;   // 8 n
};

class Activation {
public:
    // Reuses its buffer if it is large enough. False if n is not a positive multiple of 128.
    // Pass the type of the weights: Q1_0 also gets its lookup tables if the CPU can use them.
    // The Q1_0 kernels accept a view without tables but are slower.
    bool quantize(const float* x, int64_t n, Type weights);
    // Same without tables. Uses AVX2 when available; force_scalar selects the plain code,
    // which gives identical bits.
    bool quantize(const float* x, int64_t n, bool force_scalar = false);
    const ActivationView& view() const { return v_; }

private:
    struct Free { void operator()(uint8_t* p) const; };
    bool reserve(std::unique_ptr<uint8_t, Free>& buf, int64_t& capacity, int64_t bytes);
    std::unique_ptr<uint8_t, Free> buf_, lut_;
    int64_t capacity_ = 0, lut_capacity_ = 0;
    ActivationView v_{};
};

// ---------------------------------------------------------------------------------------------
// Fast kernels: Q1_0, IQ1_S and IQ1_M
// ---------------------------------------------------------------------------------------------
enum class Isa { Scalar, Avx2, Avx512 };

struct CpuFeatures {
    bool avx2;         // AVX2 + FMA + F16C + BMI1/2, enabled by the OS
    bool avx512;       // F, CD, BW, DQ, VL, enabled by the OS
    bool avx512_vnni;  // reported only: no kernel uses it
};
const CpuFeatures& cpu_features();
Isa best_isa();
const char* isa_name(Isa isa);

// Applies `rows` consecutive rows of W to `batch` vectors (1..kMaxBatch) that all have the
// same length n = columns, a whole number of blocks: y[v][r] = W[r] . x[v].
// The weights are read and decoded once for the whole batch.
constexpr int kMaxBatch = 8;
using MatVecI8Fn = void (*)(const uint8_t* w, int64_t rows, const ActivationView* x, int batch, float* const* y);

// Kernel for (type, isa), or nullptr if there is none or this CPU cannot run it.
// Isa::Scalar is the plain evaluation of the int8 scheme (decoded weight * scale * a) and is
// the reference for the SIMD kernels; compared with matvec_ref it isolates the activation error.
MatVecI8Fn matvec_i8_kernel(Type t, Isa isa);

}  // namespace eng::quant
