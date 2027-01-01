// Internal. Included by translation units built with /arch:AVX2 and /arch:AVX512: no inline functions here.
#pragma once
#include "quant/quant.h"

namespace eng::cpuexp::detail {

#define ENG_CPUEXP_KERNEL(name) \
    void name(const uint8_t* w, int64_t rows, const quant::ActivationView* x, int batch, float* const* y)
ENG_CPUEXP_KERNEL(iq2_xxs_avx2);
ENG_CPUEXP_KERNEL(iq2_xxs_avx512);
ENG_CPUEXP_KERNEL(iq2_xs_avx2);
ENG_CPUEXP_KERNEL(iq2_xs_avx512);
ENG_CPUEXP_KERNEL(mxfp4_avx2);
ENG_CPUEXP_KERNEL(mxfp4_avx512);

// IQ1_S prepared for the processor (see prepared.h). A row of `blocks` x 256 weights: 64 bytes per block, weight
// i + 64 p of the block in bits 2p of byte i, value + 1; then 10 bytes per block: 8 signed bytes 2 k + 1, negative
// when the offset is -1.125, and the binary16 scale. The next row starts at a multiple of 64.
constexpr int64_t iq1_s_ready_stride(int64_t blocks) { return (74 * blocks + 63) / 64 * 64; }
void iq1_s_prepare(const uint8_t* src, int64_t rows, int64_t blocks, uint8_t* dst);   // any processor
ENG_CPUEXP_KERNEL(iq1_s_ready_avx512);

// h = silu(min(gate, limit)) * clamp(up, -limit, limit); limit 0 = no clamp. n multiple of 8.
void swiglu_avx2(const float* gate, const float* up, int64_t n, float limit, float* h);
// sum[i] += w * y[i]
void add_scaled_avx2(float* sum, const float* y, float w, int64_t n);

}  // namespace eng::cpuexp::detail
