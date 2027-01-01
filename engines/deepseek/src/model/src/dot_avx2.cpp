// Compiled with /arch:AVX2; called only when the CPU has AVX2 and FMA.
#include <immintrin.h>

#include "linear.h"

namespace eng::model {

// A product of two floats is exact in double, so fused and separate multiply-add agree.
double dot_avx2(const float* a, const float* b, std::int64_t n) {
    __m256d s[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    std::int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int q = 0; q < 4; ++q)
            s[q] = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i + 4 * q)), _mm256_cvtps_pd(_mm_loadu_ps(b + i + 4 * q)), s[q]);
    alignas(32) double lane[16];
    for (int q = 0; q < 4; ++q) _mm256_store_pd(lane + 4 * q, s[q]);
    for (; i < n; ++i) lane[i % 16] += static_cast<double>(a[i]) * b[i];
    for (int step = 8; step > 0; step /= 2)
        for (int l = 0; l < step; ++l) lane[l] += lane[l + step];
    return lane[0];
}

}  // namespace eng::model
