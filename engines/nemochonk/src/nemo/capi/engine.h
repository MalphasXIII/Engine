// NemoChonk as the server uses it: reads a conversation, going on from what was already read, and writes the answer.
#pragma once
#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "eng/nemo/fast.h"
#include "eng/spec/spec.h"
#include "eng/tok/tokenizer.h"
#include "eng/prof/monitor.h"
#include "eng_segments.h"
#include "live.h"

namespace eng::nemo {

struct Failure : std::runtime_error {
    int code;
    Failure(int c, const std::string& m) : std::runtime_error(m), code(c) {}
};

class Engine {
public:
    struct Piece { std::string_view text; bool control; };
    struct Ask { float temperature = 1, top_p = 1; std::uint32_t max_tokens = 0; std::optional<std::uint64_t> seed; bool calls = false; };
    using Sink = std::function<bool(int kind, std::string_view text)>;   // whole UTF-8 characters; false: stop

    struct Cycle { std::uint64_t n; double ms; std::uint32_t rows, kept; double draft = 0, model = 0, pick = 0, at = 0; std::uint64_t card = 0, processor = 0, copies = 0; };   // at: ms since the answer was asked; the last three: uses of experts by place, exchanges
    // The cycles of the last answer, 1,024 at most.
    std::vector<Cycle> last_cycles(std::size_t most) const;

    Engine(const std::filesystem::path& model, const std::vector<std::filesystem::path>& dirs, const std::filesystem::path& draft, FastOptions o, bool speculation);
    void generate(std::span<const Piece> prompt, const Ask& ask, const Sink& sink, eng_finish& finish);
    void cancel() { int running = 1; busy_.compare_exchange_strong(running, 2); }
    void metrics(eng_metrics& out) const;
    std::string timeline() { return live_.read(); }        // JSON, see live.h
    std::string cycles() const;                            // JSON, last 64
    std::uint32_t context() const { return context_; }
    Fast& fast() { return *fast_; }                        // for the tools
    float floor = 0.35f;                                   // a proposal goes on while its whole chance is over this
    float draw = 0;                                        // temperature of the drafter against the model's; 0 = always its best token
    float trust = 1;                                       // share of the doubt of the drafter that counts, when it draws
    std::function<void(std::size_t place, std::span<const std::pair<std::int32_t, double>> model, const Fast::Choices& draft)> watch;
    // To compare drafters on the same words: when there is a script, the answer is its tokens whatever the model draws, and
    // each pass notes all its proposals with whether they are those of the script. `written`: the last answer.
    struct Guess { float chance = 0; bool right = false; };
    std::vector<std::int32_t> script, written;
    std::vector<std::vector<Guess>> guesses;
    bool all_words = false;                                // the draft always looks at the whole vocabulary

private:
    void read(std::span<const std::int32_t> prompt, std::size_t user);
    bool cancelled() const { return busy_.load() == 2; }
    void keep();
    // What else happened while an answer was written: processor time in 100 ns, readings of the timeline.
    struct Around { std::uint64_t idle = 0, all = 0, own = 0, live = 0; };
    Around around() const;
    void tell(const Ask& ask, const eng_finish& finish, double all, const Around& then) const;
    // Conversations set aside in RAM when another one takes the card, so that small requests in between do not make a
    // long one be read again.
    struct Parked { std::vector<std::int32_t> held; std::vector<Fast::Saved> saved; std::vector<std::uint8_t> history; std::uint64_t used = 0; };
    static std::size_t common(std::span<const std::int32_t> a, std::span<const std::int32_t> prompt);
    void park();
    void law_of(std::span<const float> row, const spec::SamplingParams& law, std::vector<std::pair<std::int32_t, double>>& out);
    spec::Verdict check(std::span<const float> logits, std::span<const std::int32_t> in, std::span<const Fast::Choices> choices, bool drawn, const spec::SamplingParams& law, spec::Rng& rng);
    std::vector<std::pair<std::int32_t, double>> p_;
    std::vector<float> dense_;
    std::vector<Parked> parked_;
    std::uint64_t turn_ = 0;

    gguf::Model model_;
    tok::Tokenizer words_;
    std::unique_ptr<Fast> fast_;
    spec::Sampler sampler_;
    bool speculation_;
    std::uint32_t context_, batch_ = 0;                    // batch_: how far back the last pass allows to go
    std::int32_t think_ = -1, no_think_ = -1, calls_ = -1, args_ = -1;
    std::vector<std::int32_t> held_;                       // tokens whose positions the state holds
    std::vector<Fast::Saved> saved_;                       // by size; all of them prefixes of held_
    std::atomic<int> busy_{0}, state_{ENG_STATE_IDLE};
    std::atomic<std::uint32_t> held_count_{0};
    std::atomic<double> ttft_, prefill_, decode_, average_, accepted_;
    mutable std::mutex lock_;
    std::deque<Cycle> cycles_;
    std::vector<Cycle> answer_;                            // under lock_
    std::uint64_t cycle_ = 0;
    Live live_;
    std::unique_ptr<prof::Monitor> monitor_;               // load of the machine, twice a second
};

}  // namespace eng::nemo
