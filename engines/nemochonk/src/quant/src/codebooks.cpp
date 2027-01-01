// Tables derived from the format codebooks.
#include <array>

#include "kernels.h"

namespace eng::quant::detail {
namespace {

struct alignas(64) Plus1Table {
    std::array<uint64_t, 2048> v;
    Plus1Table() {
        for (size_t i = 0; i < v.size(); ++i) {
            uint64_t out = 0;
            for (int j = 0; j < 64; j += 8) {
                const int g = static_cast<int8_t>(iq1_grid[i] >> j);
                out |= static_cast<uint64_t>(g + 1) << j;
            }
            v[i] = out;
        }
    }
};

const Plus1Table plus1;

}  // namespace

// Filled during static initialization: do not run kernels from another static initializer.
const uint64_t* const iq1_grid_plus1 = plus1.v.data();

}  // namespace eng::quant::detail
