// Internal. Included by the translation units built with /arch:AVX2 and /arch:AVX512, so it
// must not define inline functions (the linker could keep a copy the CPU cannot run).
#pragma once
#include "quant/quant.h"

namespace eng::quant::detail {

// iq1_grid, iq2xxs_grid and iq2xs_grid are declared in the public header.
extern const uint64_t iq2s_grid[1024];
extern const int8_t iq4nl_values[16];

// iq1_grid with 1 added to every byte: 8 uint8 values in {0, 1, 2}.
extern const uint64_t* const iq1_grid_plus1;

// Groups of kActGroup elements; outputs as in ActivationView, all 32-byte aligned.
void quantize_groups_avx2(const float* x, int64_t groups, int8_t* a, uint8_t* neg, float* scale, float* sum32,
                          float* sum8);

// Fills ActivationView::lut (8 n bytes, 64-byte aligned) from a.
void build_lut_avx512(const int8_t* a, int64_t n, uint8_t* lut);

#define ENG_QUANT_KERNEL(name) \
    void name(const uint8_t* w, int64_t rows, const ActivationView* x, int batch, float* const* y)
ENG_QUANT_KERNEL(q1_0_avx2);
ENG_QUANT_KERNEL(q1_0_avx512);
ENG_QUANT_KERNEL(iq1_s_avx2);
ENG_QUANT_KERNEL(iq1_s_avx512);
ENG_QUANT_KERNEL(iq1_m_avx2);
ENG_QUANT_KERNEL(iq1_m_avx512);

}  // namespace eng::quant::detail
