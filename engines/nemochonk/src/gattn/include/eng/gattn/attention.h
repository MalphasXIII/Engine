#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "eng/gops/dense.h"
#include "eng/gops/stream_ops.h"
#include "eng/model/config.h"
#include "eng/model/ops.h"

namespace eng::gattn {

using gops::Matrix;

// Matrices stay as in the file; the other fields are GPU addresses of F32 arrays. Absent ones are 0.
struct LayerWeights {
    Matrix q_a, q_b, kv, o_a, o_b;                // o_a: 8 * 1024 rows of 4096, group after group
    std::uint64_t q_norm = 0, kv_norm = 0, sink = 0;
    Matrix comp_kv, comp_gate, index_k;           // KV sources; comp_gate only when the ratio is 2
    std::uint64_t comp_norm = 0, index_k_norm = 0;
    Matrix index_q, index_weight;                 // index sources
};

// ---- Attention over a window, shared with the draft model ----

// Packed fp4 rows; see the contract. Selected rows of one position.
struct Selection {
    std::uint64_t groups = 0;                     // packed compressed KV, 288 bytes per group
    std::uint64_t ids = 0;                        // uint32 [npos][top_k], ascending
    std::uint64_t counts = 0;                     // uint32 [npos]
};

struct CoreCall {
    std::uint32_t npos = 1;
    std::uint64_t q = 0;                          // F32 [npos][64][512], NOT rotated yet; overwritten
    std::uint64_t rope = 0;                       // F32 [npos][32][2]: cos, sin of each query position
    std::uint64_t sink = 0;                       // F32 [64]
    std::uint64_t ring = 0;                       // F32 [ring_rows][512], position p in row p % ring_rows
    std::uint32_t ring_rows = 0;
    std::uint64_t ranges = 0;                     // uint32 [npos][2]: first position (low 32 bits) and row count, 0..128
    std::uint64_t extra = 0;                      // F32 [extra_rows][512], seen by every position; may be 0
    std::uint32_t extra_rows = 0;
    const Selection* selection = nullptr;         // may be null
    std::uint64_t out = 0;                        // F32 [npos][64][512], rotated back
};

class AttentionCore {
public:
    static vk::Result<std::unique_ptr<AttentionCore>> create(vk::Kernels& kernels);
    ~AttentionCore();
    // Rotates q, attends, rotates the result back.
    vk::Status record(vk::Cmd& c, const CoreCall& call);
    // Rotates the last 64 of each 512 (or 128) wide row, then rounds to fp8 per 32 (window KV rule).
    vk::Status rotate_fp8(vk::Cmd& c, std::uint64_t rows, std::uint32_t count, std::uint64_t rope);

private:
    struct Impl;
    explicit AttentionCore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// cos and sin of the 32 pairs for positions first .. first + n - 1, computed exactly as model::Rope does.
void rope_table(const model::Rope& rope, std::int64_t first, std::uint32_t n, float* out);

// ---- The whole attention sublayer, with its state in VRAM ----

struct Options {
    std::uint32_t context_max = 131072;           // tokens; a multiple of 16
    vk::Act act = vk::Act::F32;                   // for the large matrices
};

struct TapEvent {                                 // names of src/model/README.md
    const char* name;
    int layer;
    const vk::Buffer* buffer;
    std::uint64_t offset;                         // bytes
    std::uint32_t npos, width;                    // F32 [npos][width], or uint32 for "selection"
};
using Tap = std::function<void(vk::Cmd&, const TapEvent&)>;   // may record copies; the data is visible

class Attention {
public:
    static constexpr int kRewind = 16;
    static std::uint64_t state_bytes(const model::Config& cfg, std::uint32_t context_max);   // VRAM, scratch included

    // kernels, stream, dense and core must outlive the object.
    static vk::Result<std::unique_ptr<Attention>> create(vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense,
                                                         AttentionCore& core, const model::Config& cfg,
                                                         std::vector<LayerWeights> layers, const Options& options);
    ~Attention();

    std::int64_t size() const;                    // positions of the finished passes
    std::int64_t min_size() const;                // lowest size truncate() accepts besides 0
    vk::Status truncate(std::int64_t size);       // no GPU work; no pass may be open

    // One pass of n = 1..8 new positions: begin, record for layers 0, 1, 2... in order, then end.
    // The caller guarantees that the submissions of the pass before the previous one are complete.
    vk::Status begin_pass(std::uint32_t n);
    // x, out: F32 [n][5120]. x is the normalised input ("attn_in"), out is "attn_out".
    vk::Status record(vk::Cmd& c, int layer, std::uint64_t x, std::uint64_t out);
    void end_pass(bool ok);                       // false: only truncate(0) is allowed next

    void set_tap(Tap tap);                        // empty = no cost
    void set_act(vk::Act act);                    // replaces Options::act; between passes

private:
    struct Impl;
    explicit Attention(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gattn
