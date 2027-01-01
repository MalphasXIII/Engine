// Activation quantization, CPU detection, kernel selection and the scalar int8 kernels.
#include <intrin.h>
#include <malloc.h>

#include <cmath>
#include <vector>

#include "kernels.h"

namespace eng::quant {

namespace {

void quantize_groups_scalar(const float* x, int64_t groups, int8_t* a, uint8_t* neg, float* scale, float* sum32,
                            float* sum8) {
    for (int64_t g = 0; g < groups; ++g) {
        const float* xg = x + g * kActGroup;
        float peak = 0.0f;
        for (int i = 0; i < kActGroup; ++i) peak = std::fmax(peak, std::fabs(xg[i]));
        const float s = peak / 127.0f;
        const float inv = s > 0.0f ? 127.0f / peak : 0.0f;
        int total8[16] = {};
        for (int i = 0; i < kActGroup; ++i) {
            // _mm_cvtss_si32 rounds to nearest even in the default MXCSR mode.
            int q = _mm_cvtss_si32(_mm_set_ss(xg[i] * inv));
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            const int64_t k = g * kActGroup + i;
            a[k] = static_cast<int8_t>(q);
            neg[k] = static_cast<uint8_t>(128 - q);
            total8[i / 8] += q;
        }
        scale[g] = s;
        for (int i = 0; i < 16; ++i) sum8[16 * g + i] = s * static_cast<float>(total8[i]);
        for (int h = 0; h < 4; ++h) {
            const int* t = total8 + 4 * h;
            sum32[4 * g + h] = s * static_cast<float>(t[0] + t[1] + t[2] + t[3]);
        }
    }
}

}  // namespace

void Activation::Free::operator()(uint8_t* p) const { _aligned_free(p); }

bool Activation::reserve(std::unique_ptr<uint8_t, Free>& buf, int64_t& capacity, int64_t bytes) {
    if (bytes <= capacity) return true;
    buf.reset(static_cast<uint8_t*>(_aligned_malloc(static_cast<size_t>(bytes), 64)));
    capacity = buf ? bytes : 0;
    return buf != nullptr;
}

bool Activation::quantize(const float* x, int64_t n, bool force_scalar) {
    if (n <= 0 || n % 128 != 0) return false;
    // One buffer; every array starts on a 64-byte boundary.
    const auto pad = [](int64_t v) { return (v + 63) & ~int64_t{63}; };
    const int64_t at_neg = n;
    const int64_t at_scale = at_neg + n;
    const int64_t at_sum32 = at_scale + pad(n / 32);
    const int64_t at_sum8 = at_sum32 + pad(n / 8);
    const int64_t bytes = at_sum8 + pad(n / 2);
    if (!reserve(buf_, capacity_, bytes)) return false;
    uint8_t* base = buf_.get();
    int8_t* a = reinterpret_cast<int8_t*>(base);
    uint8_t* neg = base + at_neg;
    float* scale = reinterpret_cast<float*>(base + at_scale);
    float* sum32 = reinterpret_cast<float*>(base + at_sum32);
    float* sum8 = reinterpret_cast<float*>(base + at_sum8);

    const auto fn = cpu_features().avx2 && !force_scalar ? detail::quantize_groups_avx2 : quantize_groups_scalar;
    fn(x, n / kActGroup, a, neg, scale, sum32, sum8);
    v_ = {n, a, neg, scale, sum32, sum8, nullptr};
    return true;
}

bool Activation::quantize(const float* x, int64_t n, Type weights) {
    if (!quantize(x, n)) return false;
    if (weights == Type::Q1_0 && cpu_features().avx512) {
        if (!reserve(lut_, lut_capacity_, 8 * n)) return false;
        detail::build_lut_avx512(v_.a, n, lut_.get());
        v_.lut = lut_.get();
    }
    return true;
}

namespace {

CpuFeatures detect() {
    CpuFeatures f{};
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return f;
    __cpuidex(r, 1, 0);
    const unsigned ecx1 = static_cast<unsigned>(r[2]);
    const auto bit = [](unsigned v, int i) { return ((v >> i) & 1u) != 0; };
    if (!bit(ecx1, 27)) return f;  // OSXSAVE
    const unsigned long long xcr0 = _xgetbv(0);
    __cpuidex(r, 7, 0);
    const unsigned ebx7 = static_cast<unsigned>(r[1]), ecx7 = static_cast<unsigned>(r[2]);
    const bool ymm = (xcr0 & 0x6) == 0x6;
    const bool zmm = (xcr0 & 0xe6) == 0xe6;
    f.avx2 = ymm && bit(ecx1, 28) && bit(ecx1, 12) && bit(ecx1, 29) &&  // AVX, FMA, F16C
             bit(ebx7, 5) && bit(ebx7, 3) && bit(ebx7, 8);              // AVX2, BMI1, BMI2
    f.avx512 = f.avx2 && zmm && bit(ebx7, 16) && bit(ebx7, 17) &&       // F, DQ
               bit(ebx7, 28) && bit(ebx7, 30) && bit(ebx7, 31);         // CD, BW, VL
    f.avx512_vnni = f.avx512 && bit(ecx7, 11);
    return f;
}

template <Type T>
void scalar_i8(const uint8_t* w, int64_t rows, const ActivationView* x, int batch, float* const* y) {
    const int64_t n = x[0].n;
    const int64_t stride = row_bytes(T, n);
    std::vector<float> row(static_cast<size_t>(n));
    for (int64_t r = 0; r < rows; ++r, w += stride) {
        decode_row(T, w, row.data(), n);
        for (int v = 0; v < batch; ++v) {
            double acc = 0.0;
            for (int64_t c = 0; c < n; ++c)
                acc += static_cast<double>(row[c]) * (static_cast<double>(x[v].scale[c / kActGroup]) * x[v].a[c]);
            y[v][r] = static_cast<float>(acc);
        }
    }
}

}  // namespace

const CpuFeatures& cpu_features() {
    static const CpuFeatures f = detect();
    return f;
}

Isa best_isa() {
    const CpuFeatures& f = cpu_features();
    return f.avx512 ? Isa::Avx512 : f.avx2 ? Isa::Avx2 : Isa::Scalar;
}

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx2: return "avx2";
        case Isa::Avx512: return "avx512";
    }
    return "?";
}

MatVecI8Fn matvec_i8_kernel(Type t, Isa isa) {
    const CpuFeatures& f = cpu_features();
    if ((isa == Isa::Avx2 && !f.avx2) || (isa == Isa::Avx512 && !f.avx512)) return nullptr;
    const auto pick = [isa](MatVecI8Fn scalar, MatVecI8Fn avx2, MatVecI8Fn avx512) {
        return isa == Isa::Avx512 ? avx512 : isa == Isa::Avx2 ? avx2 : scalar;
    };
    switch (t) {
        case Type::Q1_0: return pick(scalar_i8<Type::Q1_0>, detail::q1_0_avx2, detail::q1_0_avx512);
        case Type::IQ1_S: return pick(scalar_i8<Type::IQ1_S>, detail::iq1_s_avx2, detail::iq1_s_avx512);
        case Type::IQ1_M: return pick(scalar_i8<Type::IQ1_M>, detail::iq1_m_avx2, detail::iq1_m_avx512);
        default: return nullptr;
    }
}

}  // namespace eng::quant
