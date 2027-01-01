// DSpark: the small network delivered with the model. It follows the states of the last three layers of the
// large model and proposes 5 tokens at once, which the large model then checks in one pass.
#pragma once
#include "eng/core/backend.h"
#include "eng/cpuexp/cpu_experts.h"
#include "eng/gattn/attention.h"
#include "eng/gmodel/gpu_model.h"
#include "eng/io/io.h"

namespace eng::dspark {

struct Options {
    bool compact_weights = true;                  // large BF16 matrices become Q8_0 when loaded
};

struct Timing {                                   // since the last reset, milliseconds
    std::uint64_t proposals = 0, experts = 0;     // experts: distinct ones computed
    double total = 0;
    double wait_gpu = 0, wait_experts = 0;        // inside the three layers
    double base = 0;                              // of head: until the first row of logits is there
    double head = 0, sampling = 0;                // the token by token part; sampling is included in head
};

class Drafter final : public core::Drafter, public gmodel::PassListener {
public:
    static std::uint64_t vram_bytes(const gguf::Model& file, const Options& options);
    static std::uint64_t ram_bytes(const gguf::Model& file, const Options& options);
    // `file` is the DSpark GGUF. The caller registers the object with target.set_listener().
    // Everything must outlive the object. Throws core::Error.
    Drafter(vk::Device& device, vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense, gattn::AttentionCore& core,
            io::IoEngine& io, par::Pool& pool, const gguf::Model& file, gmodel::GpuModel& target, const Options& options,
            const core::Progress& progress = {});
    ~Drafter() override;

    int max_tokens() const override;              // 5
    void propose(core::Token last, int max_tokens, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) override;
    vk::Status observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) override;
    void truncated(std::int64_t size) override;

    // Largest relative error (norm of the difference over the norm of the row) of the conversion to Q8_0.
    // Stops a proposal before the first token whose chance of being reached and accepted is below this. The
    // chance is known before the token is drawn, so the law of the large model is kept. 0: never stops.
    void set_floor(float chance);
    // Leaves out an expert whose share of the weight is below this for every position that chose it. Only
    // the guesses can suffer: the large model still decides. The limit grows by `per_place` from one token to
    // the next, because the last ones are seldom reached.
    void set_skip(float share, float per_place = 0);
    float floor() const override;
    double conversion_error() const;
    Timing timing() const;
    void reset_timing();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::dspark
