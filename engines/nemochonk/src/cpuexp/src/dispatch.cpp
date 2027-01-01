#include <vector>

#include "eng/cpuexp/cpu_experts.h"
#include "kernels.h"

namespace eng::cpuexp {

namespace {

// The int8 scheme evaluated plainly, like the scalar kernels of eng_quant.
template <quant::Type T>
void scalar(const uint8_t* w, int64_t rows, const quant::ActivationView* x, int batch, float* const* y) {
    const int64_t n = x[0].n, stride = quant::row_bytes(T, n);
    std::vector<float> row(static_cast<std::size_t>(n));
    for (int64_t r = 0; r < rows; ++r, w += stride) {
        quant::decode_row(T, w, row.data(), n);
        for (int v = 0; v < batch; ++v) {
            double acc = 0;
            for (int64_t c = 0; c < n; ++c)
                acc += static_cast<double>(row[c]) * (static_cast<double>(x[v].scale[c / quant::kActGroup]) * x[v].a[c]);
            y[v][r] = static_cast<float>(acc);
        }
    }
}

}  // namespace

quant::MatVecI8Fn kernel(quant::Type type, quant::Isa isa) {
    using quant::Isa;
    using quant::Type;
    if (const auto k = quant::matvec_i8_kernel(type, isa)) return k;
    const quant::CpuFeatures& f = quant::cpu_features();
    if ((isa == Isa::Avx2 && !f.avx2) || (isa == Isa::Avx512 && !f.avx512)) return nullptr;
    const auto pick = [isa](quant::MatVecI8Fn s, quant::MatVecI8Fn a2, quant::MatVecI8Fn a5) {
        return isa == Isa::Avx512 ? a5 : isa == Isa::Avx2 ? a2 : s;
    };
    switch (type) {
        case Type::IQ2_XXS: return pick(scalar<Type::IQ2_XXS>, detail::iq2_xxs_avx2, detail::iq2_xxs_avx512);
        case Type::IQ2_XS: return pick(scalar<Type::IQ2_XS>, detail::iq2_xs_avx2, detail::iq2_xs_avx512);
        case Type::MXFP4: return pick(scalar<Type::MXFP4>, detail::mxfp4_avx2, detail::mxfp4_avx512);
        default: return nullptr;
    }
}

}  // namespace eng::cpuexp
