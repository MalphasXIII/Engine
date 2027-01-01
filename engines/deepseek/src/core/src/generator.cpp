#include "eng/core/generator.h"
#include "utf8.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <random>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

namespace eng::core {
namespace {
constexpr double unknown = std::numeric_limits<double>::quiet_NaN();

std::int64_t monotonic() {
#ifdef _WIN32
    static const auto frequency = [] {
        LARGE_INTEGER hz{};
        QueryPerformanceFrequency(&hz);
        return hz.QuadPart;
    }();
    LARGE_INTEGER tick{};
    QueryPerformanceCounter(&tick);
    if (frequency > 0) return tick.QuadPart / frequency * 1000000000 +
        static_cast<std::int64_t>(static_cast<double>(tick.QuadPart % frequency) * 1e9 / static_cast<double>(frequency));
#endif
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::uint64_t random_seed() {
#ifdef _WIN32
    std::uint64_t seed = 0;
    if (BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(&seed), static_cast<ULONG>(sizeof(seed)),
                        BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0)
        throw Error(ENG_E_INTERNAL, "system random generator failed");
    return seed;
#else
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32) ^ device();
#endif
}
std::uint32_t count32(std::size_t size) {
    return static_cast<std::uint32_t>(std::min<std::size_t>(size, std::numeric_limits<std::uint32_t>::max()));
}
double rate(std::uint32_t count, std::int64_t elapsed) {
    return elapsed > 0 ? static_cast<double>(count) * 1e9 / static_cast<double>(elapsed) : unknown;
}
std::int32_t mode_code(Mode mode) { return static_cast<std::int32_t>(mode) + 1; }

struct Output {
    std::array<std::string, 2> chunks;
    std::string partial;
    std::string combined;
    bool thinking = false;

    std::string& slot() { return chunks[thinking ? ENG_TEXT_REASONING : ENG_TEXT_CONTENT]; }
    void close_partial() {
        if (!partial.empty()) { slot().append("\xef\xbf\xbd"); partial.clear(); }
    }
    void bytes(std::string_view text) {
        combined.assign(partial);
        combined.append(text);
        partial.clear();
        std::string_view input(combined);
        auto& current = slot();
        while (!input.empty()) {
            const auto part = utf8::inspect(input);
            if (part.incomplete) { partial.assign(input); break; }
            if (part.valid) current.append(input.substr(0, part.count));
            else current.append("\xef\xbf\xbd");
            input.remove_prefix(part.count);
        }
    }
};
}
struct Generator::Impl {
    Backend& backend;
    GeneratorOptions options;
    Clock now;
    Model& model;
    const Text& tokenizer;
    spec::Sampler sampler;
    spec::Controller controller{{}};
    spec::NgramDrafter ngram{{}};
    spec::Draft draft;
    std::vector<float> logits;
    std::vector<Token> processed;
    Output output;
    std::atomic<int> busy{0};
    std::atomic<std::int32_t> state{ENG_STATE_IDLE};
    std::atomic<std::int32_t> mode;
    std::atomic<std::uint32_t> context_tokens{0};
    const std::uint32_t context_max;
    std::atomic<double> ttft{unknown}, prefill{unknown}, decode{unknown}, average{unknown}, acceptance{unknown};
    std::optional<Mode> sequence_mode;
    mutable std::mutex cycles_lock;
    std::array<Cycle, 64> last_cycles{};
    std::uint64_t cycle_count = 0;

    Impl(Backend& b, const GeneratorOptions& opts, Clock clock)
        : backend(b), options(opts), now(clock ? std::move(clock) : Clock(monotonic)),
          model(b.model()), tokenizer(b.text()), sampler(model.vocab()), logits(model.vocab() * (spec::kMaxWindow + 1)),
          mode(mode_code(opts.default_mode)), context_max(count32(static_cast<std::size_t>(std::max<std::int64_t>(0, model.context_max())))) {
        if (model.max_batch() < 8 || context_max < 2 || opts.default_mode > Mode::Approx ||
            !(opts.max_skipped_weight >= 0. && opts.max_skipped_weight <= 1.))
            throw Error(ENG_E_INVALID, "invalid engine options or model limits");
        draft.tokens.reserve(spec::kMaxWindow);
        draft.q.reserve(5 * model.vocab());
    }
    bool cancelled() const { return busy.load(std::memory_order_acquire) == 2; }
    void begin_metrics() {
        ttft.store(unknown, std::memory_order_relaxed);
        prefill.store(unknown, std::memory_order_relaxed);
        decode.store(unknown, std::memory_order_relaxed);
        average.store(unknown, std::memory_order_relaxed);
        acceptance.store(unknown, std::memory_order_relaxed);
    }
    void rewind(std::size_t length) {
        if (model.size() != static_cast<std::int64_t>(length)) model.truncate(static_cast<std::int64_t>(length));
        processed.resize(length);
        context_tokens.store(count32(length), std::memory_order_relaxed);
    }
    void forward(std::span<const Token> tokens, int rows) {
        if (cancelled()) throw Error(ENG_E_CANCELLED, "generation cancelled");
        try { model.forward(tokens, rows, std::span(logits).first(static_cast<std::size_t>(rows) * sampler.vocab())); }
        catch (...) {
            try { model.truncate(0); } catch (...) {}
            processed.clear();
            sequence_mode.reset();
            context_tokens.store(0, std::memory_order_relaxed);
            throw;
        }
        processed.insert(processed.end(), tokens.begin(), tokens.end());
        context_tokens.store(count32(processed.size()), std::memory_order_relaxed);
    }
};
Generator::Generator(Backend& backend, const GeneratorOptions& options, Clock clock)
    : impl_(std::make_unique<Impl>(backend, options, std::move(clock))) {}
Generator::~Generator() = default;
void Generator::cancel() {
    int active = 1;
    impl_->busy.compare_exchange_strong(active, 2, std::memory_order_acq_rel);
}
void Generator::metrics(eng_metrics& out) const {
    const auto& g = *impl_;
    out = {};
    out.struct_size = static_cast<std::uint32_t>(sizeof(out));
    out.state = g.state.load(std::memory_order_acquire);
    out.mode = g.mode.load(std::memory_order_relaxed);
    out.context_tokens = g.context_tokens.load(std::memory_order_relaxed);
    out.context_max = g.context_max;
    out.ttft_ms = g.ttft.load(std::memory_order_relaxed);
    out.prefill_tps = g.prefill.load(std::memory_order_relaxed);
    out.decode_tps = g.decode.load(std::memory_order_relaxed);
    out.average_tps = g.average.load(std::memory_order_relaxed);
    out.speculative_accept_rate = g.acceptance.load(std::memory_order_relaxed);
    out.ssd_read_bytes_per_s = out.cache_hit_rate = out.skipped_weight = out.cpu_percent = out.gpu_percent = unknown;
    out.vram_used = out.vram_total = out.ram_used = out.ram_total = ENG_U64_UNKNOWN;
    out.experts_vram = out.experts_ram = out.experts_loaded_from_ssd = ENG_U64_UNKNOWN;
    g.backend.fill_metrics(out);
}
std::vector<Generator::Cycle> Generator::cycles() const {
    const auto& g = *impl_;
    const std::scoped_lock hold(g.cycles_lock);
    std::vector<Cycle> out;
    const std::uint64_t size = g.last_cycles.size();
    for (auto n = g.cycle_count > size ? g.cycle_count - size : 0; n < g.cycle_count; ++n) out.push_back(g.last_cycles[n % size]);
    return out;
}
void Generator::generate(const Request& request, const Sink& sink, Finish& finish) {
    auto& g = *impl_;
    int idle = 0;
    if (!g.busy.compare_exchange_strong(idle, 1, std::memory_order_acq_rel))
        throw Error(ENG_E_INVALID, "generation already active");
    struct Release {
        Impl& g;
        ~Release() {
            if (g.state.load(std::memory_order_relaxed) != ENG_STATE_ERROR)
                g.state.store(ENG_STATE_IDLE, std::memory_order_release);
            g.busy.store(0, std::memory_order_release);
        }
    } release{g};
    finish = {};
    const auto selected = request.mode.value_or(g.options.default_mode);
    if (!sink || request.messages.empty() || selected > Mode::Approx ||
        !std::isfinite(request.temperature) || request.temperature < 0 || request.temperature > 2 ||
        !(request.top_p > 0 && request.top_p <= 1) || request.effort < 0 || request.effort > 100)
        throw Error(ENG_E_INVALID, "invalid generation request");
    for (const auto& message : request.messages)
        if (message.role < ENG_ROLE_SYSTEM || message.role > ENG_ROLE_ASSISTANT ||
            !utf8::valid(message.content) || !utf8::valid(message.reasoning))
            throw Error(ENG_E_INVALID, "invalid chat message");

    g.begin_metrics();
    g.state.store(ENG_STATE_PREFILL, std::memory_order_release);
    const auto started = g.now();
    try {
        auto prompt = g.tokenizer.encode_chat(request.messages, request.effort);
        finish.prompt_tokens = count32(prompt.size());
        if (prompt.size() >= g.context_max) throw Error(ENG_E_CONTEXT, "prompt leaves no room for a response");
        if (prompt.empty()) throw Error(ENG_E_INVALID, "empty encoded prompt");

        std::size_t common = 0;
        if (g.sequence_mode == selected && g.model.size() == static_cast<std::int64_t>(g.processed.size())) {
            const auto limit = std::min(prompt.size() - 1, g.processed.size());
            while (common < limit && g.processed[common] == prompt[common]) ++common;
            if (g.model.min_size() < 0 || common < static_cast<std::size_t>(g.model.min_size())) common = 0;
        }
        g.rewind(common);
        g.model.set_mode(selected, selected == Mode::Approx ? g.options.max_skipped_weight : 0.f);
        g.sequence_mode = selected;
        g.mode.store(mode_code(selected), std::memory_order_relaxed);
        g.controller.reset();
        g.ngram.clear();
        g.ngram.append(prompt);
        g.output.thinking = request.effort > 0;
        g.output.partial.clear();
        for (auto& chunk : g.output.chunks) chunk.clear();

        const auto prefill_start = g.now();
        const auto batch = static_cast<std::size_t>(g.model.max_batch());
        for (std::size_t offset = common; offset < prompt.size();) {
            const auto count = std::min(batch, prompt.size() - offset);
            g.forward(std::span(prompt).subspan(offset, count), offset + count == prompt.size() ? 1 : 0);
            offset += count;
        }
        g.prefill.store(rate(count32(prompt.size() - common), g.now() - prefill_start), std::memory_order_relaxed);
        g.state.store(ENG_STATE_DECODE, std::memory_order_release);
        const auto limit = std::min(g.context_max - finish.prompt_tokens,
            request.max_tokens ? request.max_tokens : std::numeric_limits<std::uint32_t>::max());
        const spec::SamplingParams params{request.temperature, request.top_p, 0.f, 0};
        spec::Rng rng(request.seed ? *request.seed : random_seed());
        const auto vocab = g.sampler.vocab();
        std::uint64_t proposed = 0, accepted = 0;
        std::optional<std::int64_t> first_token, last_token;
        bool first_text = true;
        bool stopped = false;
        const auto flush = [&] {
            for (std::size_t k = 0; k < g.output.chunks.size(); ++k) {
                auto& text = g.output.chunks[k];
                if (text.empty()) continue;
                if (first_text) {
                    g.ttft.store(static_cast<double>(g.now() - started) / 1e6, std::memory_order_relaxed);
                    first_text = false;
                }
                if (!sink(static_cast<std::int32_t>(k), text)) return false;
                text.clear();
            }
            return true;
        };
        const auto consume = [&](Token token) {
            if (token == g.tokenizer.end_of_turn()) { stopped = true; return false; }
            ++finish.completion_tokens;
            last_token = g.now();
            if (!first_token) first_token = last_token;
            g.ngram.append(std::span(&token, 1));
            if (token == g.tokenizer.end_of_thinking()) {
                if (g.output.thinking) g.output.close_partial();
                g.output.thinking = false;
            } else if (!g.tokenizer.is_control(token)) g.output.bytes(g.tokenizer.bytes(token));
            return true;
        };

        // After every pass, so that the interface can show the speed while the answer is written.
        const auto publish = [&](std::int64_t now) {
            g.average.store(rate(finish.completion_tokens, now - started), std::memory_order_relaxed);
            if (first_token && last_token && finish.completion_tokens > 1)
                g.decode.store(rate(finish.completion_tokens - 1, *last_token - *first_token), std::memory_order_relaxed);
            if (proposed) g.acceptance.store(static_cast<double>(accepted) / static_cast<double>(proposed), std::memory_order_relaxed);
        };

        Token last = g.sampler.sample(std::span(g.logits).first(vocab), params, rng);
        if (!g.cancelled()) static_cast<void>(consume(last));
        if (!flush()) cancel();

        while (!stopped && !g.cancelled() && finish.completion_tokens < limit) {
            const auto base = g.processed.size();
            int window = g.options.speculation ? g.controller.next_window() : 0;
            window = std::min({window, static_cast<int>(std::min<std::uint32_t>(7, limit - finish.completion_tokens - 1)),
                               static_cast<int>(std::min<std::size_t>(7, g.context_max - base - 1)),
                               g.model.max_batch() - 1});
            auto* const neural = g.options.speculation ? g.backend.drafter() : nullptr;
            const float floor = neural ? neural->floor() : 0;
            if (floor > 0)
                window = std::min({static_cast<int>(std::min<std::uint32_t>(7, limit - finish.completion_tokens - 1)),
                                   static_cast<int>(std::min<std::size_t>(7, g.context_max - base - 1)), g.model.max_batch() - 1});
            else if (window < spec::kMinWindow) window = 0;
            g.draft.tokens.clear();
            g.draft.q.clear();
            const auto draft_start = g.now();
            if (window > 0 && floor > 0) {
                // The drafter weighs each token before drawing it. A proposal it carried to the end may go on
                // with text already seen, by the same rule.
                const auto most = std::min({window, neural->max_tokens(), 5});
                neural->propose(last, most, params, rng, g.draft);
                if (g.draft.tokens.size() > static_cast<std::size_t>(most)) throw Error(ENG_E_INTERNAL, "neural draft exceeds the window");
                if (g.draft.tokens.size() == static_cast<std::size_t>(most) && window > most) {
                    std::array<Token, spec::kMaxWindow> prefix{};
                    double chance = 1;
                    for (std::size_t i = 0; i < g.draft.tokens.size(); ++i) prefix[i] = g.draft.tokens[i].id, chance *= g.draft.tokens[i].confidence;
                    g.ngram.draft(std::span(prefix).first(g.draft.tokens.size()), window - most, g.draft.tokens);
                    std::size_t keep = static_cast<std::size_t>(most);
                    while (keep < g.draft.tokens.size() && (chance *= g.draft.tokens[keep].confidence) >= floor) ++keep;
                    g.draft.tokens.resize(keep);
                }
                window = static_cast<int>(g.draft.tokens.size());
            } else if (window) {
                if (neural) {
                    const auto model_window = std::min({window, neural->max_tokens(), 5});
                    if (model_window > 0) neural->propose(last, model_window, params, rng, g.draft);
                    if (g.draft.tokens.size() > static_cast<std::size_t>(model_window))
                        throw Error(ENG_E_INTERNAL, "neural draft exceeds the window");
                }
                std::array<Token, spec::kMaxWindow> prefix{};
                for (std::size_t i = 0; i < g.draft.tokens.size(); ++i) prefix[i] = g.draft.tokens[i].id;
                g.ngram.draft(std::span(prefix).first(g.draft.tokens.size()), window - static_cast<int>(g.draft.tokens.size()), g.draft.tokens);
                const auto trim = g.controller.trim(g.draft.tokens);
                if (trim >= spec::kMinWindow) window = std::min(trim, window);
                else if (g.draft.q.empty()) window = 0;
                else window = std::min(window, static_cast<int>(g.draft.tokens.size()));
                g.draft.tokens.resize(static_cast<std::size_t>(window));
                if (!g.draft.q.empty()) {
                    const auto model_count = std::count_if(g.draft.tokens.begin(), g.draft.tokens.end(),
                        [](const auto& t) { return t.source == spec::Source::Model; });
                    const auto size = static_cast<std::size_t>(model_count) * vocab;
                    if (g.draft.q.size() < size) throw Error(ENG_E_INTERNAL, "neural draft probabilities are incomplete");
                    g.draft.q.resize(size);
                }
            }
            const auto verifying = g.now();
            std::array<Token, spec::kMaxWindow + 1> input{};
            input[0] = last;
            for (int i = 0; i < window; ++i) input[static_cast<std::size_t>(i + 1)] = g.draft.tokens[static_cast<std::size_t>(i)].id;
            const auto lines = static_cast<std::size_t>(window + 1);
            g.forward(std::span(input).first(lines), static_cast<int>(lines));
            const auto ended = g.now();
            const auto verdict = window ? spec::verify(g.sampler, std::span(g.logits).first(lines * vocab), g.draft, params, rng) :
                spec::Verdict{0, g.sampler.sample(std::span(g.logits).first(vocab), params, rng)};
            if (window == 0 || window >= spec::kMinWindow)
                g.controller.report({window, verdict.accepted,
                    static_cast<double>(std::max<std::int64_t>(0, verifying - draft_start)) / 1e6,
                    static_cast<double>(std::max<std::int64_t>(1, ended - verifying)) / 1e6});
            proposed += static_cast<std::uint64_t>(window);
            accepted += static_cast<std::uint64_t>(verdict.accepted);
            int consumed = 0;
            while (consumed < verdict.accepted && !g.cancelled() &&
                   consume(g.draft.tokens[static_cast<std::size_t>(consumed)].id)) ++consumed;
            g.rewind(base + 1 + static_cast<std::size_t>(consumed));
            if (!stopped && !g.cancelled()) {
                last = verdict.next;
                static_cast<void>(consume(last));
            }
            if (last_token) publish(*last_token);
            if (!flush()) cancel();
            const auto over = static_cast<double>(g.now() - draft_start) / 1e6;
            const std::scoped_lock hold(g.cycles_lock);
            const auto n = ++g.cycle_count;
            g.last_cycles[(n - 1) % g.last_cycles.size()] = {n, over, static_cast<std::uint32_t>(lines), static_cast<std::uint32_t>(consumed + 1)};
        }

        if (!g.cancelled()) {
            g.output.close_partial();
            if (!flush()) cancel();
        }
        finish.reason = g.cancelled() ? ENG_FINISH_CANCELLED : stopped ? ENG_FINISH_STOP : ENG_FINISH_LENGTH;
        publish(g.now());
    } catch (const Error& e) {
        if (e.code() == ENG_E_CANCELLED) { finish.reason = ENG_FINISH_CANCELLED; return; }
        if (e.code() == ENG_E_CONTEXT || e.code() == ENG_E_INVALID) throw;
        g.state.store(ENG_STATE_ERROR, std::memory_order_release);
        try { g.model.truncate(0); } catch (...) {}
        g.processed.clear();
        g.sequence_mode.reset();
        g.context_tokens.store(0, std::memory_order_relaxed);
        throw;
    } catch (...) {
        g.state.store(ENG_STATE_ERROR, std::memory_order_release);
        try { g.model.truncate(0); } catch (...) {}
        g.processed.clear();
        g.sequence_mode.reset();
        g.context_tokens.store(0, std::memory_order_relaxed);
        throw;
    }
}
}
