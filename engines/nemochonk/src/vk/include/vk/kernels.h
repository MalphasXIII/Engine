// GPU kernels: activation conversion, matrix times 1..8 vectors, one full expert.
//
// Weights stay in the GGUF block layout, rows one after the other. A matrix may start at any
// 4-byte aligned address. Columns must be a multiple of 256 (64 for F32, Q8_0 and BF16, 128 for MXFP4).
#pragma once
#include <map>
#include <memory>
#include <mutex>

#include "vk/device.h"

namespace eng::vk {

// Values are the GGUF tensor type ids.
enum class WType : uint32_t { F32 = 0, Q8_0 = 8, Q5_K = 13, IQ2_XXS = 16, IQ2_XS = 17, IQ1_S = 19, IQ1_M = 29, BF16 = 30, MXFP4 = 39, Q1_0 = 41,
                              S2 = 102 };   // ours: 2 bits, one scale per row; see nemo/src/screen.h
const char* wtype_name(WType t);
uint64_t wtype_row_bytes(WType t, uint64_t cols);   // 0 if cols is not supported for this type

// How the input vectors are represented. I8 is symmetric per group of 64 (eng_quant: 128);
// F32 is the unapproximated path and the only one for F32 and BF16; F16 scales each group to [-1, 1];
// I8Planar is a Q1_0-only reordering of I8.
enum class Act : uint32_t { I8 = 0, F32 = 1, F16 = 2, I8Planar = 3 };
const char* act_name(Act a);
uint64_t act_bytes(Act a, uint64_t n, uint32_t nvec);   // size of the activation records

constexpr uint32_t kMaxBatch = 8;

struct MatvecKind {
    WType type = WType::Q1_0;
    Act act = Act::I8;
    uint32_t batch = 1;
    uint32_t subgroup = 64;
    bool compact_grid = false;   // IQ1 types: 4 KiB codebook instead of 16 KiB
    auto operator<=>(const MatvecKind&) const = default;
};

// GPU-visible job record; build with matvec_job() / hidden_job().
struct GpuJob {
    uint64_t w = 0, w2 = 0, x = 0, y = 0;
    uint32_t row_bytes = 0, row_bytes2 = 0, cols = 0, rows = 0, slots = 0, nvec = 0, pad0 = 0, pad1 = 0;
};
static_assert(sizeof(GpuJob) == 64);
// slots: 4 bits per output slot, the index of its vector in the activation records.
constexpr uint32_t kIdentitySlots = 0x76543210u;
// y receives floats [slot][row].
GpuJob matvec_job(WType t, uint64_t w, uint32_t rows, uint32_t cols, uint64_t x_records, uint32_t nvec, uint64_t y,
                  uint32_t slots = kIdentitySlots);

class Kernels {
public:
    static Result<std::unique_ptr<Kernels>> create(Device& dev);
    Device& device() { return dev_; }

    // Pipelines are compiled on first use and cached. Call once at start-up to avoid a stall.
    Result<const Pipeline*> matvec_pipeline(const MatvecKind& k);
    Result<const Pipeline*> hidden_pipeline(WType gate, WType up, Act a, uint32_t batch);

    // Each record_* adds one dispatch and no barrier.
    // x: nvec vectors of n floats (n a multiple of 64), `stride` floats apart.
    Status record_act(Cmd& c, Act a, uint64_t x, uint32_t stride, uint32_t n, uint32_t nvec, uint64_t records);
    // `count` GpuJob at `jobs`, all of kind k, with at most max_rows rows each.
    Status record_matvec(Cmd& c, const MatvecKind& k, uint64_t jobs, uint32_t count, uint32_t max_rows);
    Status record_hidden(Cmd& c, WType gate, WType up, Act a, uint32_t batch, uint64_t jobs, uint32_t count, uint32_t rows);
    // out[pos] = sum of weight * src over terms[ranges[pos] .. ranges[pos+1]), plus out if add.
    Status record_accumulate(Cmd& c, uint64_t terms, uint64_t ranges, uint32_t npos, uint32_t n, uint64_t out, bool add);

private:
    explicit Kernels(Device& d) : dev_(d) {}
    uint64_t grid(WType t) const;
    Device& dev_;
    Buffer grids_;
    Pipeline act_[4], accumulate_;
    std::mutex mutex_;
    std::map<MatvecKind, Pipeline> matvec_;
    std::map<uint64_t, Pipeline> hidden_;
};

// One selected expert of a layer, with the positions of the batch that use it.
struct ExpertUse {
    uint64_t gate = 0, up = 0, down = 0;   // GPU addresses of the three matrices
    uint32_t count = 0;                    // 1..8 positions
    uint8_t pos[kMaxBatch] = {};
    float weight[kMaxBatch] = {};
};

// Runs a set of experts of one layer for up to 8 positions:
//   h = silu(min(gate x, 10)) * clamp(up x, -10, 10);  out[pos] += weight * down h
// Owns the scratch memory. One recording at a time: call record() again only after the previous
// submission is complete, or use one ExpertRunner per submission in flight.
class ExpertRunner {
public:
    struct Shape {
        uint32_t n_embd = 5120, n_ff = 2304;
        uint32_t max_experts = 48, max_uses = 48;   // max_uses: sum of `count` over the experts
    };
    static Result<std::unique_ptr<ExpertRunner>> create(Kernels& k, const Shape& s);

    // x: npos vectors of n_embd floats; out: the same, overwritten, or accumulated if `add`.
    // Records four dispatch steps with the barriers between them, and one before returning.
    Status record(Cmd& c, WType gate, WType up, WType down, Act act, std::span<const ExpertUse> experts,
                  uint64_t x, uint32_t npos, uint64_t out, bool add);

private:
    explicit ExpertRunner(Kernels& k) : k_(k) {}
    Kernels& k_;
    Shape s_;
    Buffer params_, scratch_;
};

}  // namespace eng::vk
