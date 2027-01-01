#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "eng/spec/spec.h"
#include "eng_core.h"

namespace eng::core {

using spec::Token;
enum class Mode : std::uint8_t { Exact, Performance, Approx };

// Carries an ENG_E_* code.
class Error : public std::runtime_error {
public:
    Error(std::int32_t code, const std::string& message) : std::runtime_error(message), code_(code) {}
    std::int32_t code() const { return code_; }

private:
    std::int32_t code_;
};

// One sequence. Called by one thread at a time.
class Model {
public:
    virtual ~Model() = default;
    virtual std::size_t vocab() const = 0;
    virtual std::int64_t context_max() const = 0;
    virtual int max_batch() const = 0;                    // tokens per forward(), at least 8
    virtual std::int64_t size() const = 0;                // tokens already processed
    // Lowest size truncate() accepts besides 0; only the last few tokens can be taken back.
    virtual std::int64_t min_size() const = 0;
    virtual void truncate(std::int64_t size) = 0;         // 0 starts a new sequence
    virtual void set_mode(Mode mode, float max_skipped_weight) = 0;
    // Appends 1..max_batch() tokens. Writes the logits of the last `rows` of them (0..8), in order,
    // rows * vocab() floats. After an exception only truncate(0) is allowed.
    virtual void forward(std::span<const Token> tokens, int rows, std::span<float> logits) = 0;
};

// Neural drafter. It follows the model by itself, truncations included.
class Drafter {
public:
    virtual ~Drafter() = default;
    // Smallest chance of being reached and accepted that a proposal keeps. Above 0, the drafter stops by
    // itself and may propose fewer tokens than the usual window, or none.
    virtual float floor() const { return 0; }
    virtual int max_tokens() const = 0;                   // 1..7
    // `last` is known but not yet processed by the model. Appends Source::Model tokens to `out`, and
    // their distributions to out.q unless greedy.
    virtual void propose(Token last, int max_tokens, const spec::SamplingParams& params, spec::Rng& rng, spec::Draft& out) = 0;
};

struct ChatMessage {
    std::int32_t role = ENG_ROLE_USER;
    std::string content;
    std::string reasoning;
};

class Text {
public:
    virtual ~Text() = default;
    // Whole prompt, start of the answer included. effort 0 = thinking off, else 1..100.
    virtual std::vector<Token> encode_chat(std::span<const ChatMessage> messages, int effort) const = 0;
    virtual const std::string& bytes(Token id) const = 0;  // may be a part of a UTF-8 character
    virtual bool is_control(Token id) const = 0;           // never shown
    virtual Token end_of_turn() const = 0;
    virtual Token end_of_thinking() const = 0;
};

struct Backend {
    virtual ~Backend() = default;
    virtual Model& model() = 0;
    virtual Drafter* drafter() = 0;                        // may be null
    virtual const Text& text() const = 0;
    virtual std::string model_id() const = 0;
    // Fills what it measures itself: VRAM, RAM, SSD, experts, hit rate, CPU and GPU load.
    // Any thread, at any time, cheap.
    virtual void fill_metrics(eng_metrics& m) const = 0;
};

using Progress = std::function<bool(std::uint64_t done, std::uint64_t total)>;   // false = cancel

// Defined by the real engine, and by the tests. Throws Error.
std::unique_ptr<Backend> make_backend(const eng_options& options, const Progress& progress);

}  // namespace eng::core
