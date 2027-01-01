#pragma once
#include <cstdint>
#include <memory>
#include <span>

#include "vk/kernels.h"

namespace eng::gops {

struct Matrix {                                   // GGUF block layout, rows one after the other
    std::uint64_t address = 0;                    // GPU address, multiple of 4
    vk::WType type = vk::WType::Q8_0;
    std::uint32_t rows = 0, cols = 0;             // cols: multiple of 256, or of 64 for Q8_0 and BF16
};

// Products of matrices of any supported type with 1..8 vectors, on top of vk::Kernels.
class DenseRunner {
public:
    struct Limits {
        std::uint32_t steps = 256;                // products between two begin()
        std::uint64_t record_bytes = 64ull << 20; // activation records between two begin()
        std::uint32_t frames = 3;                 // independent sets of the above
        bool shared = false;                      // one activation memory for all frames: their work must run one after the other
    };
    struct Step {
        Matrix w;
        std::uint64_t x = 0;                      // F32 [npos], x_stride floats apart
        std::uint64_t y = 0;                      // F32 [npos][w.rows], tightly packed
        std::uint32_t x_stride = 0;               // 0 = w.cols
        // A product may read other vectors than the npos of the call: x then holds `vectors` of them, and result i of
        // the `count` ones is for vector slots >> 4 i & 15. 0 = npos, 0 = vectors.
        std::uint32_t vectors = 0, count = 0, slots = vk::kIdentitySlots;
    };
    static vk::Result<std::unique_ptr<DenseRunner>> create(vk::Kernels& kernels, const Limits& limits);
    ~DenseRunner();

    // Takes the next frame. The submission that used it last, `frames` begin() ago, must be complete:
    // the caller guarantees it.
    // Workgroups a product is cut into at most, for every runner. For tuning; no recording may be under way.
    static void set_waves(std::uint32_t n);
    void begin();
    // One wave: converts each distinct (x, stride, cols, representation) once, barrier, all products,
    // barrier. The steps of one call are independent of each other. BF16 always uses Act::F32.
    vk::Status record(vk::Cmd& c, vk::Act act, std::uint32_t npos, std::span<const Step> steps);

private:
    struct Impl;
    explicit DenseRunner(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gops
