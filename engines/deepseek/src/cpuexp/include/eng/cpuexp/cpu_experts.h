#pragma once
#include <cstdint>
#include <memory>
#include <span>

#include "eng/model/sources.h"
#include "eng/par/pool.h"
#include "quant/quant.h"

namespace eng::cpuexp {

// Fastest int8 kernel for a weight type on this CPU: those of eng_quant, plus IQ2_XXS, IQ2_XS and
// MXFP4 written here. nullptr if the type is unknown. Isa::Scalar is the reference.
quant::MatVecI8Fn kernel(quant::Type type, quant::Isa isa);

struct Shape {
    std::uint32_t dim = 5120, ffn = 2304;
    std::uint32_t max_jobs = 48;                  // experts of one start()
    float limit = 10.0f;                          // SwiGLU clamp, 0 = none
};

struct Job {
    model::WeightSlice gate, up, down;            // no alignment required
    std::uint8_t mask = 0;                        // bit p: position p uses this expert
    float weight[8] = {};                         // by position
    // The same weights prepared for the processor (see prepared.h). All three or none.
    const std::uint8_t* ready[3] = {};
};

// Runs experts on the processor. One layer at a time, driven by one thread.
class CpuExperts {
public:
    CpuExperts(par::Pool& pool, const Shape& shape);   // throws std::invalid_argument or std::bad_alloc
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;

    // Inputs of the layer: F32 [npos][dim], npos 1..8. Converted here once; x may be reused afterwards.
    void set_input(const float* x, std::uint32_t npos);
    // Starts the jobs on the pool and returns. The weights must stay valid until finish().
    // Several start()/finish() pairs may follow one set_input().
    void start(std::span<const Job> jobs);
    bool finished() const;                        // never blocks
    // The caller helps, waits, then adds the results: out[p] += sum over jobs of weight[p] * expert(x[p]).
    void finish(float* out);                      // F32 [npos][dim]

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::cpuexp
