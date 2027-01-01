// One expert applied to many positions by one thread, 768 -> 4096 -> 768: the weights are read once. Activations in F32.
#pragma once
#include <cstdint>
#include <vector>

namespace eng::nemo::block {

struct Use { const float* x; float weight; float* sum; };   // x [768]; sum [768] += weight * expert(x)

class Expert {
public:
    Expert();
    // up: MXFP4 rows; columns: the second matrix as in columns.h. The uses of one call must have different sums.
    void run(const std::uint8_t* up, const std::uint8_t* columns, const Use* uses, int count);

    // The two halves. h [count][4096] after the activation.
    static void first(const std::uint8_t* up, const float* const* x, int count, float* h);
    static void second(const std::uint8_t* columns, const float* h, int count, float* y);   // y [count][768], overwritten

private:
    std::vector<float> h_, y_;
};

}  // namespace eng::nemo::block
