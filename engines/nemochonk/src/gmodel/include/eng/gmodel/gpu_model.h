#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>

#include "eng/approx/chooser.h"
#include "eng/core/backend.h"
#include "eng/cpuexp/cpu_experts.h"
#include "eng/gattn/attention.h"
#include "eng/gguf/model.h"
#include "eng/io/io.h"
#include "eng/memio/memio.h"

namespace eng::gmodel {

// Follows every pass; the draft model implements it.
class PassListener {
public:
    virtual ~PassListener() = default;
    // hidden: F32 [n][3][dim], the inputs of layers 37, 38, 39, copies averaged, visible to shaders.
    // Records its own work; `first` is the position of the first of the n rows.
    virtual vk::Status observe(vk::Cmd& c, std::int64_t first, std::uint32_t n, std::uint64_t hidden) = 0;
    virtual void truncated(std::int64_t size) = 0;
};

// All must outlive the model. Between passes nothing of the model is running on the GPU.
// dense: frames >= 2; one frame holds one layer, at most 32 products and 8 MiB of activation records.
struct Parts {
    vk::Device& device;
    vk::Kernels& kernels;
    gops::StreamOps& stream;
    gops::DenseRunner& dense;
    gattn::AttentionCore& core;
    const gguf::Model& file;
    io::IoEngine& io;
    mem::ExpertStore& store;
    memio::ExpertGpu& gpu;
    cpuexp::CpuExperts& cpu;
    memio::EngramReader& engram;
    approx::Chooser& chooser;
};

struct Options {
    std::uint32_t context_max = 131072;
    vk::Act exact_act = vk::Act::F32;             // shared matrices, Exact and Performance modes
    vk::Act fast_act = vk::Act::I8;               // shared matrices, Approx mode
    vk::Act expert_act = vk::Act::I8;
    // Expert RAM the card may read in place, over PCIe, while the processor computes the other experts of
    // the layer. 0: never. What the driver refuses stays with the processor.
    std::uint64_t direct_ram_bytes = 0;
    // Applies the router of the next layer to the current stream, and copies the experts it names from RAM to
    // a landing area of the card before they are needed: at most this many per layer. 0: never. Needs
    // direct_ram_bytes. A wrong guess costs a copy, never a different result.
    std::uint32_t ahead = 0;
    // The chance that an expert named by the early router is computed is learned while writing. False: a fixed
    // chance by rank.
    bool ahead_learned = true;
    // RAM for second copies of the experts the processor computes most, in a layout it computes faster (see
    // cpuexp/prepared.h). 0: none.
    std::uint64_t prepared_bytes = 0;
    // The experts of a layer are shared out between the processor and the card so that both should finish
    // together, by costs learned from the passes just computed. False: the processor keeps what is in RAM.
    bool balance = true;
    // Small work on the second queue so that the driver does not lower the clock between two submissions: about
    // 2800 MHz while writing instead of 2650. Gain of a few percent, uncertain (dspark_bench --abba awake).
    bool keep_awake = true;
};

struct Timing {                                   // since the last reset, milliseconds
    std::uint64_t passes = 0, positions = 0, submissions = 0;
    double total = 0;
    double wait_route = 0;                        // CPU blocked on the attention and router results
    double wait_disk = 0, wait_cpu_experts = 0;   // CPU blocked on these
    std::uint64_t cpu_experts = 0, direct_experts = 0;   // computed from RAM: by the processor, by the card
    // Experts of each layer, summed over the passes: time of the processor, time of the card, and by how much
    // the first to finish waited for the other. The card's time is measured by its own clock.
    std::array<float, 64> layer_cpu{}, layer_card{};
    double card_idle = 0, cpu_idle = 0;
    double cpu_scale = 0, unit_ms = 0, link_gb_per_s = 0;   // the costs learned, as they are now
    std::uint64_t ahead_copied = 0, ahead_used = 0, ahead_late = 0;   // late: right guess, copy not finished
    std::uint64_t ready_used = 0, ready_made = 0;   // prepared copies: computed by the processor, made
    // The caller's own work between the router's answer and the next recording: choosing the experts, opening the
    // layer in the store, handing them out, sharing them out, submitting the card's, starting the processor, copies
    // ahead; and closing the layer in the store.
    enum Step { Choose, Open, HandOut, Share, SubmitExperts, StartCpu, Ahead, Close, Convert, kSteps };
    std::array<double, kSteps> step{};
    double wait_logits = 0, record = 0;           // record: time spent recording and submitting
};

class GpuModel final : public core::Model {
public:
    // VRAM needed besides the expert slots: weights, state, scratch.
    static std::uint64_t vram_bytes(const gguf::Model& file, const Options& options);
    // Loads the shared weights. Throws core::Error; progress returning false cancels.
    GpuModel(const Parts& parts, const Options& options, const core::Progress& progress = {});
    ~GpuModel() override;

    std::size_t vocab() const override;
    // Writes what the early router named and what was then computed, for tuning. For each layer: 4 x u32 {magic,
    // pass, layer, positions}; positions x 16 x {RouteEntry, u32 in RAM}; u32 count; count x 2 x u32 {expert, mask
    // of the positions computed, bit 31 when the expert was in VRAM}. nullptr: stops.
    void trace_ahead(std::FILE* file);
    void set_ahead_learned(bool on);
    void set_group_copies(bool on);               // false: one call to the driver for each copy ahead
    void set_cpu_first(bool on);                  // false: submits the experts of the card before starting the processor
    void set_poll(std::uint32_t us);              // asks for the router's answer in a loop this long before sleeping
    void set_record_early(bool on);               // false: records a layer only once the processor has finished
    void set_prepared(bool on);                   // false: the copies are kept, but neither used nor renewed          // for comparisons
    void set_keep_awake(bool on);             // for comparisons; needs Options::keep_awake
    void keep_awake();                        // for work of others on the same card, between two passes
    std::int64_t context_max() const override;
    int max_batch() const override;               // 8
    std::int64_t size() const override;
    std::int64_t min_size() const override;
    void truncate(std::int64_t size) override;
    std::uint64_t direct_ram_bytes() const;       // what the driver accepted
    void set_mode(core::Mode mode, float max_skipped_weight) override;
    void forward(std::span<const core::Token> tokens, int rows, std::span<float> logits) override;

    void set_listener(PassListener* listener);    // may be null; between passes only
    void set_tap(gattn::Tap tap);                 // every step, names of src/model/README.md
    // For the draft model, which has no embedding and no output matrix of its own.
    void embedding(core::Token token, std::span<float> out) const;
    gops::Matrix output_matrix() const;
    Timing timing() const;
    void reset_timing();

private:
    friend struct Access;                         // tests and tools: src/access.h
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gmodel
