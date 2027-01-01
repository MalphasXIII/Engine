#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace eng::spec {

using Token = std::int32_t;
inline constexpr int kMinWindow = 4;
inline constexpr int kMaxWindow = 7;

// xoshiro256++ seeded through splitmix64: same seed, same sequence on every machine.
class Rng {
public:
    explicit Rng(std::uint64_t seed);
    std::uint64_t next();
    double uniform();                             // [0, 1), 53 bits

private:
    std::array<std::uint64_t, 4> s_{};
};

struct SamplingParams {
    float temperature = 1.0f;                     // 0 = greedy
    float top_p = 1.0f;                           // (0, 1]
    float min_p = 0.0f;                           // [0, 1)
    std::int32_t top_k = 0;                       // 0 = off
};

struct Draft;
struct Verdict;

class Sampler {
public:
    explicit Sampler(std::size_t vocab);          // throws std::invalid_argument on 0
    std::size_t vocab() const;
    // Final distribution after temperature, top_k, top_p, min_p; sums to 1. Greedy: 1 on the argmax.
    void probabilities(std::span<const float> logits, const SamplingParams& p, std::span<float> out);
    Token sample(std::span<const float> logits, const SamplingParams& p, Rng& rng);

private:
    friend Verdict verify(Sampler&, std::span<const float>, const Draft&, const SamplingParams&, Rng&);

    std::size_t vocab_;
    std::vector<float> scratch_;
    std::vector<std::int32_t> order_;
    std::vector<double> precise_;
    std::vector<float> input_;
    std::uint8_t kernel_;
};

enum class Source : std::uint8_t { Model, Ngram };

struct DraftToken {
    Token id = 0;
    float confidence = 0;                         // estimated chance of acceptance, 0..1
    Source source = Source::Model;
};

struct Draft {
    std::vector<DraftToken> tokens;               // 0..kMaxWindow; Model tokens come before Ngram tokens
    // One row of `vocab` probabilities per Model token: the distribution that token was SAMPLED from.
    // May be empty: then every token is treated as deterministic.
    std::vector<float> q;
};

struct NgramConfig {
    int min_match = 2;
    int max_match = 8;
    std::size_t max_history = std::size_t{1} << 20;   // tokens searched; older ones are forgotten
};

class NgramDrafter {
public:
    explicit NgramDrafter(const NgramConfig& config);
    ~NgramDrafter();
    NgramDrafter(const NgramDrafter&) = delete;
    NgramDrafter& operator=(const NgramDrafter&) = delete;

    void append(std::span<const Token> tokens);
    void truncate(std::size_t length);            // undo; length <= size(), else std::invalid_argument
    std::size_t size() const;                     // tokens appended and not undone, forgotten ones included
    void clear();
    // Continue history + prefix with up to max_tokens tokens (Source::Ngram), appended to `out`.
    void draft(std::span<const Token> prefix, int max_tokens, std::vector<DraftToken>& out) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

struct Verdict {
    int accepted = 0;                             // drafted tokens kept, 0..n
    Token next = 0;                               // token chosen by the target model right after them
};

// logits: (n + 1) rows of vocab. Row i is the target's output after the last known token and i drafted tokens.
Verdict verify(Sampler& sampler, std::span<const float> logits, const Draft& draft,
               const SamplingParams& p, Rng& rng);

struct ControllerConfig {
    double half_life_passes = 32;
    double min_gain = 1.03;                       // speculation must beat plain decoding by this factor
    int probe_interval = 64;                      // passes between two trials of a disabled or rarely used window
};

struct PassReport {
    int window = 0;                               // drafted tokens verified: 0 or 4..7
    int accepted = 0;
    double draft_ms = 0;
    double verify_ms = 0;                         // whole target pass, expert loading included
};

class Controller {
public:
    explicit Controller(const ControllerConfig& config);
    // Largest window worth drafting now: 0 (plain decoding) or 4..7.
    int next_window() const;
    // After drafting: how many of these tokens to verify, 0 or 4..min(7, size).
    int trim(std::span<const DraftToken> draft) const;
    void report(const PassReport& pass);
    double acceptance_rate() const;               // recent accepted / drafted, 0 when unknown
    double expected_tokens_per_second(int window) const;   // 0 when unknown
    void reset();

private:
    ControllerConfig config_;
    std::vector<double> state_;
};

}  // namespace eng::spec
