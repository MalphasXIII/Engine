#include "engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

#include <immintrin.h>
#include <windows.h>

#include "eng/nemo/words.h"
#include "utf8.h"

namespace eng::nemo {
namespace {
using Clock = std::chrono::steady_clock;
constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t kSaved = 6, kEvery = 4096, kParked = 5, kWorth = 256;   // kWorth: fewer tokens are read again sooner than kept
constexpr std::uint64_t kParkedBytes = 1500ull << 20;
constexpr float kMinP = 0.005f;                            // model card, with temperature 1 and top_p 1
constexpr std::uint32_t kDrafts = 7;
constexpr std::size_t kBulk = 128, kBulkEvery = 8192;      // tokens from which they are read layer after layer; states kept in between
double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double rate(double n, double t) { return t > 0 ? 1e3 * n / t : kUnknown; }

// Tokens to whole characters.
struct Writer {
    std::string partial, text;
    void add(std::string_view bytes) {
        std::string all = std::move(partial);
        all.append(bytes), partial.clear();
        for (std::string_view in(all); !in.empty();) {
            const auto c = core::utf8::inspect(in);
            if (c.incomplete) { partial.assign(in); break; }
            if (c.valid) text.append(in.substr(0, c.count));
            else text.append("\xef\xbf\xbd");
            in.remove_prefix(c.count);
        }
    }
    void close() { if (!partial.empty()) text.append("\xef\xbf\xbd"), partial.clear(); }
};
}  // namespace

Engine::Engine(const std::filesystem::path& model, const std::vector<std::filesystem::path>& dirs, const std::filesystem::path& draft, FastOptions o, bool speculation)
    : model_(gguf::Model::open(model, dirs, std::nullopt, {.keep_cached = true})), words_(model_.metadata()), sampler_(262144),
      speculation_(speculation && !draft.empty()), context_(o.context), ttft_(kUnknown), prefill_(kUnknown), decode_(kUnknown), average_(kUnknown), accepted_(kUnknown) {
    const auto usage = std::filesystem::path(model.wstring() + L".nc_eprof");
    if (std::filesystem::exists(usage)) o.usage = usage;
    if (speculation_) o.dflash = draft;
    if (speculation_ && o.screen > 0) o.draft_words = draft_words(words_);
    fast_ = std::make_unique<Fast>(model_, o);
    floor = fast_->draft_cut();
    // The card with the most memory is the one in use.
    const auto cards = prof::adapters();
    if (const auto best = std::max_element(cards.begin(), cards.end(), [](const auto& a, const auto& b) { return a.vram_total < b.vram_total; }); best != cards.end())
        monitor_ = std::make_unique<prof::Monitor>(best->luid);
    const auto id = [&](const char* s) { return words_.special_id(s).value_or(-1); };
    think_ = id("[THINK]"), no_think_ = id("[/THINK]"), calls_ = id("[TOOL_CALLS]"), args_ = id("[ARGS]");
}

void Engine::keep() {
    if (!fast_->size() || (!saved_.empty() && saved_.back().size == fast_->size())) return;
    if (saved_.size() >= kSaved) saved_.erase(saved_.begin() + 1);   // the first is the beginning conversations share
    saved_.push_back(fast_->save());
}

std::size_t Engine::common(std::span<const std::int32_t> a, std::span<const std::int32_t> prompt) {
    const std::size_t most = std::min(prompt.size() - 1, a.size());
    std::size_t n = 0;
    while (n < most && a[n] == prompt[n]) ++n;
    return n;
}

// Sets the conversation of the card aside, up to its last saved state.
void Engine::park() {
    if (saved_.empty() || saved_.back().size < kWorth) return;
    const std::uint32_t n = saved_.back().size;
    Parked p;
    p.held.assign(held_.begin(), held_.begin() + n), p.used = ++turn_;
    // The beginning, the middle and the end are enough to come back to.
    p.saved.push_back(saved_.front());
    if (saved_.size() > 2) p.saved.push_back(saved_[saved_.size() - 2]);
    if (saved_.size() > 1) p.saved.push_back(saved_.back());
    p.history = fast_->history(n);
    std::erase_if(parked_, [&](const Parked& o) { return o.held.size() <= p.held.size() && std::equal(o.held.begin(), o.held.end(), p.held.begin()); });
    parked_.push_back(std::move(p));
    const auto bytes = [&] {
        std::uint64_t b = 0;
        for (const Parked& o : parked_) { b += o.history.size(); for (const auto& s : o.saved) b += s.data.size(); }
        return b;
    };
    while (parked_.size() > 1 && (parked_.size() > kParked || bytes() > kParkedBytes))
        parked_.erase(std::min_element(parked_.begin(), parked_.end(), [](const Parked& a, const Parked& b) { return a.used < b.used; }));
}

// Reads what the state does not hold yet. user: where the first message of the user starts.
void Engine::read(std::span<const std::int32_t> prompt, std::size_t user) {
    std::size_t common = Engine::common(held_, prompt);
    // From where each conversation could go on.
    const auto resume = [](const std::vector<Fast::Saved>& saved, std::size_t upto) { std::size_t best = 0; for (const auto& s : saved) if (s.size <= upto) best = std::max<std::size_t>(best, s.size); return best; };
    const std::size_t here = held_.size() - common <= batch_ ? common : resume(saved_, common);
    std::size_t there = here;
    Parked* other = nullptr;
    for (Parked& p : parked_) if (const std::size_t n = resume(p.saved, Engine::common(p.held, prompt)); n > there) there = n, other = &p;
    const char* from_where = other ? "a conversation set aside" : "the conversation on the card";
    if (other) {
        Parked p = std::move(*other);                      // out of the list: park() may drop conversations
        parked_.erase(parked_.begin() + (other - parked_.data()));
        park();
        held_.clear(), saved_.clear(), batch_ = 0;
        fast_->truncate(0);
        fast_->put_history(p.history, static_cast<std::uint32_t>(p.held.size()));
        for (const auto& s : p.saved) if (s.size == there) fast_->restore(s);
        held_.assign(p.held.begin(), p.held.begin() + static_cast<std::ptrdiff_t>(there));
        for (auto& s : p.saved) if (s.size <= there) saved_.push_back(s);
        if (p.held.size() > there + kWorth) p.used = ++turn_, parked_.push_back(std::move(p));   // another end may be asked again
        common = there;
    } else if (!saved_.empty() && saved_.back().size > here + kWorth) park();
    std::fprintf(stderr, "NemoChonk: %zu tokens asked, %zu taken up from %s, %zu set aside\n", prompt.size(), there, there ? from_where : "nothing", parked_.size());
    if (common < held_.size()) {
        while (!saved_.empty() && saved_.back().size > common) saved_.pop_back();
        if (held_.size() - common <= batch_) fast_->truncate(static_cast<std::uint32_t>(common));
        else if (!saved_.empty()) fast_->restore(saved_.back()), common = saved_.back().size;
        else fast_->truncate(0), common = 0;
        batch_ = 0;
    }
    held_.resize(common);
    const auto t0 = Clock::now();
    const std::size_t from = common;
    bool bulk = !std::getenv("NEMO_BY_8");
    while (held_.size() + 1 < prompt.size()) {
        if (cancelled()) return;
        const std::size_t at = held_.size();
        const std::size_t end = std::min(at < user ? user : prompt.size() - 1, (at / kBulkEvery + 1) * kBulkEvery);
        if (bulk && end - at >= kBulk) {
            bulk = fast_->read(prompt.subspan(at, end - at), 4096, [this] { return cancelled(); });
            if (bulk) {
                batch_ = 0, held_count_ = fast_->size();
                if (fast_->size() != end) { held_.clear(), saved_.clear(); return; }   // given up on the way: nothing is left
                held_.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(end));
                prefill_ = rate(static_cast<double>(end - from), ms(t0));
                keep();
                continue;
            }
        }
        std::size_t to = std::min({at + Fast::kMaxBatch, prompt.size() - 1, (at / kEvery + 1) * kEvery});
        if (at < user && user < to) to = user;
        fast_->forward(prompt.subspan(at, to - at));
        held_.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(to));
        batch_ = static_cast<std::uint32_t>(to - at), held_count_ = static_cast<std::uint32_t>(to);
        prefill_ = rate(static_cast<double>(to - from), ms(t0));
        if (to == user || to % kEvery == 0 || to + 1 == prompt.size()) keep();
    }
}

void Engine::generate(std::span<const Piece> pieces, const Ask& ask, const Sink& sink, eng_finish& finish) {
    int idle = 0;
    if (!busy_.compare_exchange_strong(idle, 1)) throw Failure(ENG_E_INVALID, "une réponse est déjà en cours");
    struct Release { Engine& e; ~Release() { if (e.state_ != ENG_STATE_ERROR) e.state_ = ENG_STATE_IDLE; e.busy_ = 0; } } release{*this};
    if (!std::isfinite(ask.temperature) || ask.temperature < 0 || ask.temperature > 2 || !(ask.top_p > 0 && ask.top_p <= 1)) throw Failure(ENG_E_INVALID, "réglages de tirage invalides");
    std::vector<std::int32_t> prompt;
    std::size_t user = 0;
    for (const Piece& p : pieces) {
        if (p.control) {
            const auto id = words_.special_id(p.text);
            if (!id) throw Failure(ENG_E_INVALID, "token spécial inconnu : " + std::string(p.text));
            if (!user && p.text == "[INST]") user = prompt.size();
            prompt.push_back(*id);
        } else for (auto t : words_.encode(p.text, false)) prompt.push_back(t);
    }
    finish.prompt_tokens = static_cast<std::uint32_t>(prompt.size()), finish.context_max = context_;
    if (prompt.empty()) throw Failure(ENG_E_INVALID, "conversation vide");
    if (prompt.size() + 1 >= context_) throw Failure(ENG_E_CONTEXT, "la conversation ne laisse pas de place à une réponse");

    { const std::scoped_lock hold(lock_); answer_.clear(); }
    written.clear(), guesses.clear();
    const auto started = Clock::now();
    ttft_ = prefill_ = decode_ = average_ = accepted_ = kUnknown;
    state_ = ENG_STATE_PREFILL;
    // For a draw, the publisher's floor: a token under 1/200 of the best one is never drawn. Those may keep the score
    // of the 2-bit copy; a little more is made right, so that none is on the wrong side.
    fast_->tuning().screen_below = (std::log(1 / kMinP) + 0.7f) * ask.temperature;
    // The short list of the draft holds French, English and code: another alphabet in the conversation needs them all.
    const std::size_t foreign = static_cast<std::size_t>(std::count_if(prompt.begin(), prompt.end(), [&](std::int32_t t) { return !words_.is_special(t) && !western(words_.bytes(t)); }));
    fast_->tuning().few_words = !all_words && foreign * 50 < prompt.size();
    const spec::SamplingParams law{.temperature = ask.temperature, .top_p = ask.top_p, .min_p = kMinP};
    std::random_device random;
    spec::Rng rng(ask.seed ? *ask.seed : (std::uint64_t{random()} << 32) ^ random());
    struct Quiet { Engine& e; ~Quiet() { e.live_.stop(*e.fast_); } } quiet{*this};
    try {
        read(prompt, user);
        const Around before = around();
        const std::uint32_t room = context_ - finish.prompt_tokens, asked = ask.max_tokens ? std::min(ask.max_tokens, room) : room, limit = script.empty() ? asked : std::min(asked, static_cast<std::uint32_t>(script.size()));
        Writer out;
        bool thinking = false, stopped = false, first = true;
        Clock::time_point begun{};
        const auto flush = [&] {
            if (out.text.empty()) return;
            if (first) ttft_ = ms(started), first = false;
            if (!sink(thinking ? ENG_TEXT_REASONING : ENG_TEXT_CONTENT, out.text)) cancel();
            out.text.clear();
        };
        const auto take = [&](std::int32_t t) {
            if (t == words_.eos()) { stopped = true; return; }
            written.push_back(t);
            if (!finish.completion_tokens++) begun = Clock::now();
            if (!words_.is_special(t)) { out.add(words_.bytes(t)); return; }
            out.close(), flush();
            if (t == think_ || t == no_think_) thinking = t == think_;
            else if (ask.calls && (t == calls_ || t == args_) && !sink(ENG_TEXT_CONTROL, words_.bytes(t))) cancel();
        };
        std::int32_t last = prompt.back();                 // not read yet: the first pass is one like the others
        double proposed = 0, kept = 0;
        FastStats then = fast_->stats();
        while (!stopped && !cancelled() && finish.completion_tokens < limit) {
            live_.before(*fast_);
            const auto t0 = Clock::now();
            if (!first && state_ != ENG_STATE_DECODE) state_ = ENG_STATE_DECODE;
            const std::uint32_t base = fast_->size(), most = std::min({kDrafts, limit - finish.completion_tokens - 1, context_ - base - 2});
            std::vector<std::int32_t> in{last};
            spec::Draft draft;
            std::vector<Fast::Choices> choices;
            const bool drawn = draw > 0 && ask.temperature > 0;
            if (speculation_ && most) {
                float all = 1;
                const auto proposals = fast_->propose(last, most, &choices, drawn ? Fast::Draw{draw * ask.temperature, [&] { return rng.uniform(); }} : Fast::Draw{});
                if (!script.empty()) {
                    auto& g = guesses.emplace_back();
                    for (std::size_t i = 0; i < proposals.size(); ++i) g.push_back({proposals[i].chance, proposals[i].token == script[finish.completion_tokens + i]});
                }
                for (const auto& p : proposals) {
                    // Kept or not without looking at the token drawn: the law of the answer depends on it.
                    if ((all *= drawn ? 1 - trust * (1 - p.chance) : p.chance) < floor) break;
                    in.push_back(p.token), draft.tokens.push_back({p.token, std::clamp(p.chance, 0.f, 1.f), spec::Source::Ngram});   // not drawn: taken as certain
                }
            }
            const auto n = static_cast<std::uint32_t>(in.size());
            const auto drafted = Clock::now();
            const auto logits = fast_->forward(in, n);
            const auto verified = Clock::now();
            const std::size_t vocab = logits.size() / n;
            spec::Verdict v = ask.temperature > 0 ? check(logits, in, choices, drawn, law, rng) : n > 1 ? spec::verify(sampler_, logits, draft, law, rng) : spec::Verdict{0, sampler_.sample(logits.first(vocab), law, rng)};
            if (!script.empty()) {
                int same = 0;
                while (same + 1 < static_cast<int>(n) && in[static_cast<std::size_t>(same) + 1] == script[finish.completion_tokens + static_cast<std::size_t>(same)]) ++same;
                v = {same, script[finish.completion_tokens + static_cast<std::size_t>(same)]};
            }
            const auto picked = Clock::now();
            std::uint32_t good = 0;
            while (good < static_cast<std::uint32_t>(v.accepted) && !stopped) { take(in[good + 1]); if (!stopped) ++good; }
            fast_->truncate(base + 1 + good), batch_ = 1 + good;
            held_.insert(held_.end(), in.begin(), in.begin() + 1 + good), held_count_ = static_cast<std::uint32_t>(held_.size());
            if (!stopped) take(last = v.next);
            flush();
            proposed += n - 1, kept += v.accepted;
            if (proposed > 0) accepted_ = kept / proposed;
            average_ = rate(finish.completion_tokens, ms(started));
            if (finish.completion_tokens > 1) decode_ = rate(finish.completion_tokens - 1, ms(begun));
            live_.after(*fast_, {t0, drafted, verified, picked, Clock::now()});
            const std::scoped_lock hold(lock_);
            const auto part = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const FastStats now = fast_->stats();
            cycles_.push_back({++cycle_, ms(t0), n, good + 1, part(t0, drafted), part(drafted, verified), part(verified, picked), ms(started), now.card - then.card, now.processor - then.processor, now.moves - then.moves});
            then = now;
            answer_.push_back(cycles_.back());
            if (cycles_.size() > 64) cycles_.pop_front();
        }
        out.close(), flush();
        tell(ask, finish, ms(started), before);
        finish.reason = cancelled() ? ENG_FINISH_CANCELLED : stopped ? ENG_FINISH_STOP : ENG_FINISH_LENGTH;
    } catch (...) {
        state_ = ENG_STATE_ERROR;
        held_.clear(), saved_.clear(), parked_.clear(), held_count_ = 0, batch_ = 0;
        try { fast_->truncate(0); state_ = ENG_STATE_IDLE; } catch (...) {}
        throw;
    }
}

void Engine::metrics(eng_metrics& out) const {
    out.state = state_, out.mode = ENG_MODE_EXACT, out.context_tokens = held_count_, out.context_max = context_, out.reserved = 0;
    out.ttft_ms = ttft_, out.prefill_tps = prefill_, out.decode_tps = decode_, out.average_tps = average_, out.speculative_accept_rate = accepted_;
    out.ssd_read_bytes_per_s = out.cache_hit_rate = out.skipped_weight = out.cpu_percent = out.gpu_percent = kUnknown;
    const auto card = fast_->video_memory();
    out.vram_used = card.used, out.vram_total = card.total;
    MEMORYSTATUSEX m{sizeof m};
    if (GlobalMemoryStatusEx(&m)) out.ram_used = m.ullTotalPhys - m.ullAvailPhys, out.ram_total = m.ullTotalPhys;
    else out.ram_used = out.ram_total = ENG_U64_UNKNOWN;
    if (monitor_) {
        const auto s = monitor_->latest();
        if (s.cpu_percent) out.cpu_percent = *s.cpu_percent;
        if (s.gpu_percent) out.gpu_percent = *s.gpu_percent;
    }
    const std::uint64_t all = 28 * 512;
    out.experts_vram = fast_->experts_on_card(), out.experts_ram = all - out.experts_vram, out.experts_loaded_from_ssd = ENG_U64_UNKNOWN;
}

// What the model may write in one place, after temperature, top_p and min_p; sums to 1.
void Engine::law_of(std::span<const float> row, const spec::SamplingParams& law, std::vector<std::pair<std::int32_t, double>>& out) {
    out.clear();
    if (law.top_p < 1) {
        dense_.resize(row.size());
        sampler_.probabilities(row, law, dense_);
        for (std::size_t i = 0; i < row.size(); ++i) if (dense_[i] > 0) out.push_back({static_cast<std::int32_t>(i), dense_[i]});
    } else {
        const __m512 none = _mm512_set1_ps(-INFINITY);
        __m512 most = none;
        for (std::size_t i = 0; i < row.size(); i += 16) most = _mm512_max_ps(most, _mm512_loadu_ps(&row[i]));
        const float best = _mm512_reduce_max_ps(most), low = best + law.temperature * std::log(law.min_p);
        if (!std::isfinite(best)) throw std::runtime_error("scores that are not numbers");
        const __m512 cut = _mm512_set1_ps(low);
        for (std::size_t i = 0; i < row.size(); i += 16)
            for (std::uint32_t m = _mm512_cmp_ps_mask(_mm512_loadu_ps(&row[i]), cut, _CMP_GE_OQ); m; m &= m - 1) {
                const std::size_t t = i + _tzcnt_u32(m);
                out.push_back({static_cast<std::int32_t>(t), std::exp((static_cast<double>(row[t]) - best) / law.temperature)});
            }
    }
    double total = 0;
    for (const auto& [t, w] : out) total += w;
    for (auto& [t, w] : out) w /= total;
}

// Which proposals stay, and the token after them. A proposal x drawn with chance q(x) stays with chance min(1, p(x) / q(x));
// refused, another is drawn in what p has over q. The answer then follows p whatever the drafter thinks.
spec::Verdict Engine::check(std::span<const float> logits, std::span<const std::int32_t> in, std::span<const Fast::Choices> choices, bool drawn, const spec::SamplingParams& law, spec::Rng& rng) {
    const std::size_t n = in.size(), vocab = logits.size() / n;
    const auto pick = [&](const std::vector<std::pair<std::int32_t, double>>& from) {
        double total = 0;
        for (const auto& [t, w] : from) total += w;
        double left = rng.uniform() * total;
        std::int32_t taken = from.front().first;
        for (const auto& [t, w] : from) if (w > 0) { taken = t; if ((left -= w) < 0) break; }
        return taken;
    };
    if (watch) for (std::size_t i = 0; i + 1 < n; ++i) law_of(logits.subspan(i * vocab, vocab), law, p_), watch(i, p_, choices[i]);
    for (std::size_t i = 0;; ++i) {
        law_of(logits.subspan(i * vocab, vocab), law, p_);
        if (i + 1 == n) return {static_cast<int>(i), pick(p_)};
        const std::int32_t x = in[i + 1];
        const auto q = [&](std::int32_t t) {
            if (!drawn) return t == x ? 1.0 : 0.0;
            for (std::size_t c = 0; c < choices[i].token.size(); ++c) if (choices[i].token[c] == t) return static_cast<double>(choices[i].chance[c]);
            return 0.0;
        };
        double chance = 0;
        for (const auto& [t, w] : p_) if (t == x) chance = w;
        if (rng.uniform() * q(x) < chance) continue;
        double rest = 0;
        std::vector<std::pair<std::int32_t, double>> over = p_;
        for (auto& [t, w] : over) rest += w = std::max(0.0, w - q(t));
        return {static_cast<int>(i), pick(rest > 0 ? over : p_)};
    }
}

// One line per answer in the log, never the text.
Engine::Around Engine::around() const {
    const auto of = [](const FILETIME& t) { return std::uint64_t{t.dwHighDateTime} << 32 | t.dwLowDateTime; };
    FILETIME idle{}, kernel{}, user{}, made{}, gone{}, own_kernel{}, own_user{};
    GetSystemTimes(&idle, &kernel, &user);                 // kernel holds idle
    GetProcessTimes(GetCurrentProcess(), &made, &gone, &own_kernel, &own_user);
    return {of(idle), of(kernel) + of(user), of(own_kernel) + of(own_user), live_.reads()};
}

void Engine::tell(const Ask& ask, const eng_finish& finish, double all, const Around& then) const {
    const Around now = around();
    const auto part = [&](std::uint64_t t) { return now.all > then.all ? 100.0 * static_cast<double>(t) / static_cast<double>(now.all - then.all) : 0.0; };
    const std::uint64_t own = now.own - then.own, busy = (now.all - then.all) - (now.idle - then.idle);
    const std::scoped_lock hold(lock_);
    if (answer_.empty()) return;
    double n = 0, rows = 0, kept = 0, draft = 0, model = 0, pick = 0, passes = 0, card = 0, uses = 0, copies = 0, early = 0, early_at = 0;
    const double from = answer_.front().at - answer_.front().ms;
    for (const Cycle& c : answer_) {
        ++n, rows += c.rows, kept += c.kept, draft += c.draft, model += c.model, pick += c.pick, passes += c.ms;
        card += static_cast<double>(c.card), uses += static_cast<double>(c.card + c.processor), copies += static_cast<double>(c.copies);
        if (early < 200) early = kept, early_at = c.at;
    }
    std::fprintf(stderr, "NemoChonk: temperature %.2f, top_p %.2f; %u tokens in the prompt, %u written in %.1f s; %.0f passes, %.2f read and %.2f kept per pass; %.1f ms per pass (draft %.1f, model %.1f, choice %.1f, between passes %.1f); %.1f tok/s for the first %.0f, %.1f after; %.0f %% of the experts on the card, %.1f copies per token; processor %.0f %% here, %.0f %% elsewhere; timeline read %llu times\n",
                 ask.temperature, ask.top_p, finish.prompt_tokens, finish.completion_tokens, all / 1e3, n, rows / n, kept / n, passes / n, draft / n, model / n, pick / n, (answer_.back().at - from - passes) / n,
                 rate(early, early_at - from), early, kept > early ? rate(kept - early, answer_.back().at - early_at) : 0.0, uses > 0 ? 100 * card / uses : 0.0, copies / kept,
                 part(own), part(busy > own ? busy - own : 0), static_cast<unsigned long long>(now.live - then.live));
    std::fflush(stderr);
}

std::vector<Engine::Cycle> Engine::last_cycles(std::size_t most) const {
    const std::scoped_lock hold(lock_);
    return {answer_.begin(), answer_.begin() + static_cast<std::ptrdiff_t>(std::min(most, answer_.size()))};
}

std::string Engine::cycles() const {
    const std::scoped_lock hold(lock_);
    std::string s = "[";
    char b[120];
    for (const Cycle& c : cycles_) std::snprintf(b, sizeof b, "%s{\"n\":%llu,\"ms\":%.1f,\"rows\":%u,\"kept\":%u}", s.size() > 1 ? "," : "", static_cast<unsigned long long>(c.n), c.ms, c.rows, c.kept), s += b;
    return s + "]";
}

}  // namespace eng::nemo
