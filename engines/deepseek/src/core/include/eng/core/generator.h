#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "eng/core/backend.h"

namespace eng::core {

struct Request {
    std::vector<ChatMessage> messages;
    std::optional<Mode> mode;                              // empty = default mode
    float temperature = 1.0f;
    float top_p = 1.0f;
    std::uint32_t max_tokens = 0;                          // 0 = up to the context limit
    int effort = 75;                                       // 0 = thinking off
    std::optional<std::uint64_t> seed;
};

struct Finish {
    std::int32_t reason = ENG_FINISH_STOP;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t completion_tokens = 0;
};

struct GeneratorOptions {
    Mode default_mode = Mode::Approx;
    float max_skipped_weight = 0.35f;
    bool speculation = true;
};

// kind is ENG_TEXT_*; whole UTF-8 characters. False = stop.
using Sink = std::function<bool(std::int32_t kind, std::string_view text)>;
using Clock = std::function<std::int64_t()>;               // nanoseconds; empty = QueryPerformanceCounter

class Generator {
public:
    Generator(Backend& backend, const GeneratorOptions& options, Clock clock = {});
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // One call at a time. Throws Error; for ENG_E_CONTEXT, `finish` holds the prompt size.
    void generate(const Request& request, const Sink& sink, Finish& finish);
    void cancel();                                         // any thread
    void metrics(eng_metrics& out) const;                  // any thread, never waits for a forward()
    // Last 64 passes, oldest first: number, ms, positions read, tokens kept. Any thread.
    struct Cycle { std::uint64_t n; double ms; std::uint32_t rows, kept; };
    std::vector<Cycle> cycles() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::core
