// For the tests and the tools of this module only: replaces the input of a layer, sees which experts were
// computed and where, measures the parts of a layer on the GPU. Not part of the public interface.
#pragma once
#include <array>

#include "eng/gmodel/gpu_model.h"

namespace eng::gmodel {

struct Applied {                                  // one expert really computed
    int layer;
    std::uint16_t expert;
    bool on_gpu;
    std::uint8_t mask;
    std::array<float, 8> weight;                  // by position, 0 where mask is not set
};

struct Access {
    // Before layer l: fills stream [n][hc][dim] and pre [n][hc] and returns true to replace both.
    using Inject = std::function<bool(int layer, std::uint32_t n, float* stream, float* pre)>;
    static void set_inject(GpuModel& m, Inject f);
    static void set_applied(GpuModel& m, std::function<void(const Applied&)> f);

    // Time of each part on the GPU, in ms since the last reset_timing(). Slows the engine down.
    enum Part { Experts, Engram, AttentionPart, Router, Shared, Output, kParts };
    static void measure_parts(GpuModel& m, bool on);
    static std::array<double, kParts> parts(const GpuModel& m);
};

}  // namespace eng::gmodel
