// NemoChonk's experts on the processor: down(act(up x)), 768 -> 4096 -> 768, for up to 8 positions.
#pragma once
#include <atomic>
#include <cstdint>
#include <span>
#include <vector>

#include "eng/par/pool.h"
#include "quant/quant.h"

namespace eng::nemo {

class Latent {
public:
    static constexpr std::uint32_t kIn = 768, kHidden = 4096;
    static constexpr int kMaxJobs = 80, kMaxPos = 8;
    struct Job {
        const std::uint8_t *up = nullptr, *down = nullptr;   // MXFP4 rows; down may be null when columns is not
        const std::uint8_t* columns = nullptr;               // the second matrix as in columns.h
        std::uint32_t mask = 0;                              // positions
        float weight[kMaxPos] = {};
    };
    explicit Latent(par::Pool& pool);
    // Pieces of the first matrix of an expert, one per task: 4, 8, 16, 32 or 64. Between two passes.
    void split(int pieces);
    void start(const float* x, std::uint32_t npos, std::span<const Job> jobs);   // x is copied
    // Work of each thread while on: which half of an expert, when (steady clock, us), bytes read.
    struct Span { int worker, half; double begin, end; std::uint64_t bytes; };
    void trace(bool on);
    std::vector<Span> spans();
    void finish(float* out);                                                     // [npos][768], overwritten

private:
    static constexpr std::int64_t kDownBands = 4;
    std::int64_t up_bands_ = 16;
    struct Work {
        Job job;
        int count = 0, pos[kMaxPos] = {};
        quant::ActivationView x[kMaxPos], h[kMaxPos];
        std::atomic<std::int64_t> left{0};
        std::atomic<bool> ready{false};
    };
    void step(int worker);
    std::uint64_t work();                                  // one task; bytes read
    bool tracing_ = false;
    std::vector<std::vector<Span>> spans_;
    par::Pool& pool_;
    quant::MatVecI8Fn fn_;
    std::vector<quant::Activation> xq_, hq_;
    std::vector<float> h_, y_;
    std::vector<Work> work_;
    std::atomic<std::int64_t> next_{0};
    std::int64_t n_ = 0;
    std::uint32_t npos_ = 0;
};

}  // namespace eng::nemo
