// NemoChonk at full speed: everything on the card except the experts that do not fit, computed by the processor.
// Checked against Reference.
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "eng/nemo/reference.h"

namespace eng::nemo {

struct FastOptions {
    std::uint32_t context = 32768;     // positions kept by the attention layers
    double expert_gib = 0;             // VRAM for experts; 0 = all that is left
    std::uint32_t margin_mib = 400;    // VRAM left free when expert_gib is 0
    int threads = 8;
    bool exact_inputs = false;         // F32 instead of int8 inputs of the matrices of the card
    bool validation = false;
    bool share = false;                // an expert used by several positions is read once by the card; slower so far
    bool reuse = false;                // keeps the commands of the layers whose work does not depend on the position
    bool mtp = false;                  // loads the model's own draft layer, needed by draft()
    std::filesystem::path dflash;      // model.safetensors of DFlash 2, config.json next to it; empty = no propose()
    bool dflash_exact = false;         // its weights in BF16 instead of Q8_0
    float screen = 0;                  // output matrix through a 2-bit copy (screen.h): margin in standard errors, 0 = whole matrix
    float screen_below = 0;            // logits right down to this much under the best one, for a draw
    bool screen_audit = false;         // also computes everything and counts the misses; slow
    std::vector<std::int32_t> draft_words;   // the only tokens propose() considers, in order (words.h); empty = all. With screen only
    int split = 16;                    // tasks of the processor for the first matrix of an expert: 4 to 64
    bool few_words = true;             // false: all of them for now
    std::filesystem::path usage;       // counts of use per expert (.nc_eprof): the most used start in VRAM
    // Called while loading, with all the items every time, in bytes of the model. True gives up (std::runtime_error).
    // layer: 0 and more; kOutput: the output matrix; kDraft: DFlash 2. The copy of the experts to the card comes after.
    struct Loaded { int layer = 0; std::uint64_t done = 0, total = 0; };
    static constexpr int kOutput = -1, kDraft = -2;
    std::function<bool(std::span<const Loaded>)> progress;
    // Rolling counter of the experts used by the last `window` tokens: it decides which ones are on the card.
    std::uint32_t window = 200;
    std::uint32_t early = 0;           // while the window fills, the shares are of the tokens seen, this many at least; 0 = of the whole window
    std::uint32_t moves = 8;           // experts copied to the card per token at most; 0 = fixed placement
    float first_layers = 1.3f;         // weight of a use in the first three layers with experts
    float move_margin = 0.01f;         // how much more often than the one it replaces an expert must be used
};

struct FastStats {
    std::uint64_t passes = 0, card = 0, processor = 0, moves = 0;    // passes; expert uses by place; copies to the card
    double wait_card = 0, wait_processor = 0;             // ms spent waiting by the calling thread
    double submit = 0, route = 0, balance = 0;            // ms: calls to the driver, choice of the experts, exchanges
    double propose = 0, choose = 0;                       // ms in propose(); its part on the processor
    std::uint64_t screened = 0, reopened = 0, missed = 0; // positions, tokens computed with the true weights, wrong best (audit)
    double screen_card = 0;                               // audit: largest gap card / processor on the copy, in logits
    double worst = 0, spread = 0;                         // audit: largest and usual error, in standard errors
    double load_shared = 0, load_experts = 0, load_cached = 0, load_read = 0;   // the last two in GB // ms, before the first reset_stats()
};

class Fast {
public:
    static constexpr std::uint32_t kMaxBatch = 8, kActive = 10;

    // `model` must outlive the object. Throws std::runtime_error or gguf::Error.
    Fast(const gguf::Model& model, const FastOptions& options);
    ~Fast();
    const Config& config() const;
    std::uint32_t size() const;                           // positions read so far
    std::uint32_t experts_on_card() const;
    // Forgets the positions from n on; n may go back by the length of the last pass at most. 0 always works.
    void truncate(std::uint32_t n);

    // The state after size() positions, to come back to it after reading something else: about 45 MB. The histories of
    // the attention layers are not in it, so what is read after restore() makes the states saved further on wrong.
    struct Saved { std::uint32_t size = 0; std::vector<std::uint8_t> data; };
    Saved save();
    void restore(const Saved& s);
    // The histories of the attention layers for the first n positions, about 10 KB each: with a Saved of n positions or
    // less, a whole conversation can be set aside and taken up again.
    std::vector<std::uint8_t> history(std::uint32_t n);
    void put_history(std::span<const std::uint8_t> data, std::uint32_t n);

    // Reads 1..8 tokens. Logits of the last `rows` positions, [rows][vocab], valid until the next pass.
    std::span<const float> forward(std::span<const std::int32_t> tokens, std::uint32_t rows = 1);
    // Reads many tokens layer after layer, in groups of `group`, without logits: for long texts. Goes back like forward()
    // only to size() itself. Needs cooperative matrices; false: not available here, nothing was read.
    // stop: asked before each layer; true gives up and forgets everything.
    bool read(std::span<const std::int32_t> tokens, std::uint32_t group = 4096, const std::function<bool()>& stop = {});
    struct BulkStats { double route = 0, wait_card = 0, xeon = 0, wait_xeon = 0, stage = 0, wait_slot = 0, carry = 0, total = 0, layers = 0; std::uint64_t card = 0, copied = 0, processor = 0, copies = 0, tokens = 0; };
    BulkStats bulk_stats() const;
    // The final hidden rows of the last pass, for tests.
    std::vector<float> hidden(std::uint32_t first, std::uint32_t count);

    // Draft layer. Pair i is the hidden row of position i and the token at i + 1. Reads the pairs first,
    // first + 1, ... and returns the logits of the token after the last one. Its own hidden row then stands
    // for the position after the last pair, until the model itself reads that position.
    std::span<const float> draft(std::uint32_t first, std::span<const std::int32_t> next);

    // DFlash 2: up to 15 tokens after `last`, which follows the positions read so far and is not read yet.
    // chance: probability the drafter gives to the best candidate, given the tokens before. Says nothing of the one drawn.
    struct Proposal { std::int32_t token = 0; float chance = 0; };
    struct Choices { std::array<std::int32_t, 32> token{}; std::array<float, 32> score{}, chance{}; };   // candidates of one place, in no order
    // How a proposal is chosen: the best one at temperature 0, else drawn in `Choices::chance`, with numbers in [0, 1).
    struct Draw { float temperature = 0; std::function<double()> number; };
    static constexpr std::uint32_t kMaxDraft = 15;
    std::vector<Proposal> propose(std::int32_t last, std::uint32_t count, std::vector<Choices>* all = nullptr, const Draw& draw = {});

    // Called for each layer of each pass, the draft layer included, with [npos][kActive] experts.
    using Watch = std::function<void(int layer, std::uint32_t npos, std::span<const std::uint16_t> experts)>;
    void watch(Watch w);
    // To compare settings without loading again. May change between two passes: share, reuse, few_words, split, moves, window, early, first_layers,
    // move_margin, screen (not from or to 0), screen_below.
    FastOptions& tuning();
    struct Memory { std::uint64_t used = 0, total = 0; };
    Memory video_memory() const;
    float draft_cut() const;                              // whole chance under which proposals are not worth reading
    std::uint64_t draft_memory() const;                   // of DFlash 2, in video memory
    FastStats stats() const;
    void reset_stats();
    // Time of the card per kind of step, longest first. Slows it down a little while on.
    void profile(bool on);
    std::vector<std::pair<std::string, double>> profile() const;
    // What each part of the machine does and when, in microseconds. Slows the card down a little while on.
    struct Event { std::string lane, what; double begin = 0, end = 0; std::uint64_t vram = 0, ram = 0, to_card = 0, from_card = 0; };
    bool timeline(bool on);               // false: the clock of the card cannot be read
    std::vector<Event> timeline();        // since the last call
    std::vector<std::string> validation_messages() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::nemo
