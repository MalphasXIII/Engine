// CPU reference forward pass of DeepSeek-V4.1 (text). Written for exactness, not speed: every later
// GPU kernel is checked against it.
//
// Results do not depend on how a sequence is cut into passes: each position is computed from its own
// inputs in a fixed order of operations, so prefill, batches of 1 to 8 and single tokens give the same
// bits.
#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

#include "eng/model/config.h"
#include "eng/model/ops.h"
#include "eng/model/sources.h"

namespace eng::model {

// What to reproduce of the activation quantisation of the DeepSeek reference (details in README.md).
enum class ActQuant {
    Off,    // none
    Cache,  // everything that is stored or selects: window KV, compressed KV, index keys and queries
    Full,   // Cache, plus the inputs of the matrices that DeepSeek ships in fp8 and fp4
};

// Intermediate values, valid during the call only. Values of n consecutive positions; the first
// dimension is the position.
struct TensorEvent {
    const char* name;  // see README.md
    int layer;         // -1 outside the layers
    std::int64_t first_position;
    std::initializer_list<std::int64_t> shape;
    const float* data;
};

// Emitted once per layer and pass, before the experts are requested. Row i of `experts` and `weights`,
// `per_position` entries by decreasing biased score, belongs to position first_position + i.
struct RoutingEvent {
    int layer;
    std::int64_t first_position;
    std::int64_t positions;
    std::int64_t per_position;
    std::span<const std::int32_t> experts;
    std::span<const float> weights;  // as applied to the expert outputs, route_scale included
};

// Compressed positions attended to, ascending; emitted by the layers that select them.
struct SelectionEvent {
    int layer;
    std::int64_t position;
    std::span<const std::int32_t> compressed;
};

struct Hooks {
    std::function<void(const TensorEvent&)> tensor;
    std::function<void(const RoutingEvent&)> routing;
    std::function<void(const SelectionEvent&)> selection;
};

struct Options {
    int threads = 0;  // 0: one per logical processor
    ActQuant act_quant = ActQuant::Cache;
    // Diagnostics, for incomplete files. Neither gives the model's real output.
    int layers = 0;            // run only the first `layers` layers, without logits; 0: all
    bool skip_engram = false;  // leave the Engram contribution out
    // Default: read from the model's files.
    std::shared_ptr<FileReader> files;
    std::shared_ptr<ExpertProvider> experts;
    std::shared_ptr<EngramProvider> engram;
};

// Everything that depends on the sequence. Copyable: a copy is an independent branch.
class State {
public:
    // Positions that can always be taken back after a pass, half-filled compression groups included.
    static constexpr int kRewind = 16;

    std::int64_t size() const { return static_cast<std::int64_t>(tokens_.size()); }
    std::span<const std::int32_t> tokens() const { return tokens_; }
    // Lowest size truncate() accepts: kRewind below the longest size reached (0 or more).
    std::int64_t min_size() const { return std::max<std::int64_t>(longest_ - kRewind, 0); }
    // Forgets every position >= size. Throws std::out_of_range below min_size() or above size().
    // truncate(0) is always allowed and starts a new sequence.
    void truncate(std::int64_t size);

private:
    friend class Transformer;
    // Rows of the last positions; position p sits in slot p % capacity.
    struct Ring {
        std::vector<float> rows;
        std::int64_t capacity = 0, width = 0;
        void reset(std::int64_t cap, std::int64_t w);
        float* at(std::int64_t position) { return rows.data() + position % capacity * width; }
    };
    struct Compressed {               // one per KV source layer
        std::vector<float> kv;        // [groups][head_dim], rotated and quantised
        std::vector<float> index_k;   // [groups][index_head_dim], rotated and quantised
        Ring raw_kv, raw_score;       // compressor inputs, to rebuild a group after truncation
    };

    std::vector<std::int32_t> tokens_;
    std::int64_t longest_ = 0;
    std::vector<Ring> window_;             // per layer
    std::vector<Compressed> compressed_;   // per layer, empty unless it is a KV source
};

enum class Logits { None, Last, All };

struct Output {
    std::vector<float> logits;                // [positions][vocab]
    std::vector<std::vector<float>> captured;  // per requested layer: [n][dim]
};

class Transformer {
public:
    // Loads all weights except the experts and the Engram table. `model` must outlive the object.
    Transformer(const gguf::Model& model, Options options = {});
    ~Transformer();
    Transformer(const Transformer&) = delete;
    Transformer& operator=(const Transformer&) = delete;

    const Config& config() const;
    Hooks& hooks();  // set before a pass

    State new_state() const;
    // Appends `tokens` (one or more) to the state. `capture` names layers whose input, averaged over
    // the hyper-connection copies, is returned: the draft model reads it at layers 37, 38 and 39.
    // If this throws, the state is unusable until truncate(0).
    Output forward(State& state, std::span<const std::int32_t> tokens, Logits logits = Logits::Last,
                   std::span<const int> capture = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::model
