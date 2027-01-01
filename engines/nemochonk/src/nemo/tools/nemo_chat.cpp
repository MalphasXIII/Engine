// nemo_chat FILE.gguf [--usage FILE] [--gib X] [--threads N] [--window N] [--moves N] [--tokens N] [--dflash FILE [--draft N] [--floor P]] [--trace FILE] [--confidence FILE] [--quiet] TEXT... : one answer per
// TEXT, always the most likely token, with the speed of reading and of writing apart.
// --dflash: proposes up to N tokens per pass; stops before the first whose estimated chance, all of them right, is under P.
// --confidence: writes without speculation, but has 15 tokens proposed after each one, and compares them with what the
// model then wrote. CSV: conversation, position, place, chance announced, proposed, written, rank of the written one.
// --timeline: what the card, the Xeon and the buses do during 60 cycles of each answer, after 40 tokens. CSV.
// --record: the calls made, for nemo_pace, which times them again.
// --costs: checks a random number of the proposals, to time a pass by its number of positions.
// --trace: uint16 records, [layer][10 experts] per position, layer 0xffff before each new conversation.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

#include <windows.h>

#include "eng/nemo/fast.h"
#include "eng/nemo/words.h"
#include "eng/tok/tokenizer.h"

using namespace eng;
using Clock = std::chrono::steady_clock;

namespace {
double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
std::string utf8(const wchar_t* w) {
    std::string s(static_cast<std::size_t>(WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), static_cast<int>(s.size()), nullptr, nullptr);
    s.pop_back();
    return s;
}
}  // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::filesystem::path path, trace, confidence, timeline, record;
    std::vector<std::string> texts;
    nemo::FastOptions o;
    int count = 200;
    std::uint32_t drafts = 7;
    float floor = 0.35f;
    bool few = false, costs = false, quiet = false, profile = false;
    for (int i = 1; i < argc; ++i) {
        const std::wstring a = argv[i];
        if (a == L"--usage") o.usage = argv[++i];
        else if (a == L"--gib") o.expert_gib = std::stod(argv[++i]);
        else if (a == L"--margin") o.margin_mib = static_cast<std::uint32_t>(std::stoi(argv[++i]));
        else if (a == L"--threads") o.threads = std::stoi(argv[++i]);
        else if (a == L"--tokens") count = std::stoi(argv[++i]);
        else if (a == L"--window") o.window = static_cast<std::uint32_t>(std::stoi(argv[++i]));
        else if (a == L"--moves") o.moves = static_cast<std::uint32_t>(std::stoi(argv[++i]));
        else if (a == L"--trace") trace = argv[++i];
        else if (a == L"--dflash") o.dflash = argv[++i];
        else if (a == L"--dflash-exact") o.dflash_exact = true;
        else if (a == L"--draft") drafts = static_cast<std::uint32_t>(std::stoi(argv[++i]));
        else if (a == L"--floor") floor = std::stof(argv[++i]);
        else if (a == L"--confidence") confidence = argv[++i];
        else if (a == L"--costs") costs = true;
        else if (a == L"--screen") o.screen = std::stof(argv[++i]);
        else if (a == L"--first") o.first_layers = std::stof(argv[++i]);
        else if (a == L"--few") few = true;
        else if (a == L"--reuse") o.reuse = true;
        else if (a == L"--audit") o.screen_audit = true;
        else if (a == L"--record") record = argv[++i];
        else if (a == L"--timeline") timeline = argv[++i];
        else if (a == L"--quiet") quiet = true;
        else if (a == L"--profile") profile = true;
        else if (path.empty()) path = a;
        else texts.push_back(utf8(argv[i]));
    }
    try {
        const auto model = gguf::Model::open(path, {}, std::nullopt, {.keep_cached = true});
        const tok::Tokenizer words(model.metadata());
        auto t0 = Clock::now();
        if (few) o.draft_words = nemo::draft_words(words);
        nemo::Fast fast(model, o);
        std::printf("loaded in %.0f s (shared %.0f, experts %.0f; %.1f GB found in RAM, %.1f read), %u experts on the card\n", ms(t0) / 1e3, fast.stats().load_shared / 1e3, fast.stats().load_experts / 1e3, fast.stats().load_cached, fast.stats().load_read, fast.experts_on_card());
        std::ofstream log;
        if (!trace.empty()) {
            log.open(trace, std::ios::binary);
            fast.watch([&](int l, std::uint32_t n, std::span<const std::uint16_t> e) {
                for (std::uint32_t p = 0; p < n; ++p) {
                    const auto layer = static_cast<std::uint16_t>(l);
                    log.write(reinterpret_cast<const char*>(&layer), 2), log.write(reinterpret_cast<const char*>(&e[p * nemo::Fast::kActive]), 2 * nemo::Fast::kActive);
                }
            });
        }
        std::ofstream calls;
        if (!record.empty()) calls.open(record);
        const auto call = [&](char what, std::span<const std::int32_t> v) { if (calls.is_open()) { calls << what; for (auto x : v) calls << ' ' << x; calls << '\n'; } };
        std::vector<double> by_rows[9];
        std::uint32_t dice = 1;
        for (const std::string& text : texts) {
            std::vector<std::int32_t> in{words.bos()};
            const auto add = [&](std::string_view s, bool special) { for (auto t : words.encode(s, special)) in.push_back(t); };
            add("[MODEL_SETTINGS]", true), add("{\"reasoning_effort\": \"low\"}", false), add("[/MODEL_SETTINGS][INST]", true), add(text, false), add("[/INST]", true);
            fast.truncate(0);
            if (log.is_open()) { const std::uint16_t mark[11] = {0xffff}; log.write(reinterpret_cast<const char*>(mark), sizeof mark); }
            const auto best = [](std::span<const float> l) { return static_cast<std::int32_t>(std::max_element(l.begin(), l.end()) - l.begin()); };
            call('r', in);
            t0 = Clock::now();
            std::int32_t t = 0;
            for (std::size_t i = 0; i < in.size(); i += 8) t = best(fast.forward(std::span(in).subspan(i, std::min<std::size_t>(8, in.size() - i))));
            const double reading = ms(t0);
            fast.reset_stats();
            if (profile) fast.profile(true);
            std::vector<double> each;
            std::string out;
            t0 = Clock::now();
            std::size_t written = 0, checked = 0, passes = 0;
            struct Guess { std::vector<nemo::Fast::Proposal> p; std::vector<nemo::Fast::Choices> c; };
            struct Mark { double from, to; std::size_t rows, kept; double proposed, pruned, checked; } mark{};
            std::vector<Mark> marks;
            std::size_t cycles = 0;
            const auto us = [](Clock::time_point p) { return std::chrono::duration<double, std::micro>(p.time_since_epoch()).count(); };
            std::vector<Guess> guesses;                    // after each written token
            std::vector<std::int32_t> text_;
            struct Place { double chance = 0, right = 0, seen = 0; } place[8];
            while (written < static_cast<std::size_t>(count) && t != words.eos()) {
                const auto t1 = Clock::now();
                std::vector<std::int32_t> in_{t};
                std::vector<float> chance;
                if (!timeline.empty() && written >= 40 && !cycles) {
                    if (!fast.timeline(true)) throw std::runtime_error("the clock of the card cannot be read");
                    cycles = 1;
                } else if (cycles && cycles <= 60) {
                    marks.push_back(mark);
                    if (++cycles > 60) {
                        std::ofstream f(timeline, std::ios::app);
                        f.precision(3), f << std::fixed;
                        const auto q = &text - texts.data();
                        for (const auto& m : marks) f << q << ",cycle," << m.rows << '/' << m.kept << ',' << m.from << ',' << m.to << ",0,0,0,0\n"
                              << q << ",stage,proposals," << m.from << ',' << m.proposed << ",0,0,0,0\n" << q << ",stage,pruning," << m.proposed << ',' << m.pruned << ",0,0,0,0\n"
                              << q << ",stage,check," << m.pruned << ',' << m.checked << ",0,0,0,0\n" << q << ",stage,choice and text," << m.checked << ',' << m.to << ",0,0,0,0\n";
                        for (const auto& e : fast.timeline()) f << q << ',' << e.lane << ",\"" << e.what << "\"," << e.begin << ',' << e.end << ',' << e.vram << ',' << e.ram << ',' << e.to_card << ',' << e.from_card << '\n';
                        fast.timeline(false);
                    }
                }
                mark.from = us(Clock::now());
                if (!confidence.empty()) {
                    Guess g;
                    g.p = fast.propose(t, nemo::Fast::kMaxDraft, &g.c);
                    guesses.push_back(std::move(g)), text_.push_back(t);
                } else if (!o.dflash.empty()) {
                    float all = 1;
                    dice = dice * 1664525u + 1013904223u;
                    const std::size_t want = costs ? 1 + (dice >> 16) % 8 : 9;
                    const std::int32_t asked[2] = {t, static_cast<std::int32_t>(drafts)};
                    call('p', asked);
                    const auto proposed = fast.propose(t, drafts);
                    mark.proposed = us(Clock::now());
                    for (const auto& p : proposed) {
                        all *= p.chance;
                        if (costs ? in_.size() >= want : all < floor) break;
                        in_.push_back(p.token), chance.push_back(all);
                    }
                }
                const std::uint32_t first = fast.size(), n = static_cast<std::uint32_t>(in_.size());
                const auto t2 = Clock::now();
                mark.pruned = us(t2);
                call('f', in_);
                const auto l = fast.forward(in_, n);
                mark.checked = us(Clock::now());
                if (written > 20) by_rows[n].push_back(ms(t2));
                std::size_t ok = 0;
                std::int32_t next = best(l.first(l.size() / n));
                while (ok + 1 < n && next == in_[ok + 1] && next != words.eos()) ++ok, next = best(l.subspan(ok * (l.size() / n), l.size() / n));
                for (std::size_t i = 0; i <= ok; ++i) out += words.bytes(in_[i]);
                for (std::size_t i = 0; i + 1 < n; ++i) place[i].chance += chance[i], place[i].right += i < ok, ++place[i].seen;
                fast.truncate(first + static_cast<std::uint32_t>(ok) + 1);
                const std::int32_t kept_[1] = {static_cast<std::int32_t>(ok) + 1};
                call('k', kept_);
                t = next, written += ok + 1, checked += n, ++passes;
                each.push_back(ms(t1));
                mark.to = us(Clock::now()), mark.rows = n, mark.kept = ok + 1;
            }
            const double writing = ms(t0);
            if (!confidence.empty()) {
                text_.push_back(t);
                std::ofstream f(confidence, std::ios::app);
                for (std::size_t i = 0; i < guesses.size(); ++i)
                    for (std::size_t j = 0; j < guesses[i].p.size() && i + 1 + j < text_.size(); ++j) {
                        const auto& c = guesses[i].c[j];
                        const std::int32_t real = text_[i + 1 + j];
                        int rank = -1;
                        for (std::size_t k = 0; k < c.token.size(); ++k) if (c.token[k] == real) rank = static_cast<int>(std::count_if(c.score.begin(), c.score.end(), [&](float v) { return v > c.score[k]; }));
                        f << (&text - texts.data()) << ',' << i << ',' << j << ',' << guesses[i].p[j].chance << ',' << guesses[i].p[j].token << ',' << real << ',' << rank << '\n';
                    }
            }
            const auto s = fast.stats();
            if (!quiet) std::printf("\n> %s\n%s\n", text.c_str(), out.c_str());
            std::sort(each.begin(), each.end());
            const double n = static_cast<double>(written);
            std::printf("read %zu tokens in %.0f ms; wrote %zu tokens, %.1f tok/s, %.1f ms per token (passes: median %.1f ms, p90 %.1f); on the card %.1f %%; waits per token: card %.1f ms, processor %.1f ms; %.1f copies per token\n",
                        in.size(), reading, written, 1e3 * n / writing, writing / n, each[each.size() / 2], each[each.size() * 9 / 10],
                        100.0 * static_cast<double>(s.card) / static_cast<double>(s.card + s.processor), s.wait_card / n, s.wait_processor / n, static_cast<double>(s.moves) / n);
            std::printf("  per token: driver %.1f ms, routing %.1f, exchanges %.1f\n", s.submit / n, s.route / n, s.balance / n);
            if (o.screen > 0) std::printf("  output matrix: %.0f tokens computed again per position\n", static_cast<double>(s.reopened) / static_cast<double>(s.screened));
            if (o.screen_audit) std::printf("  audit: %llu best tokens wrong of %llu, errors %.2f usual, %.2f at most; card against processor %.4f\n",
                                          static_cast<unsigned long long>(s.missed), static_cast<unsigned long long>(s.screened), s.spread, s.worst, s.screen_card);
            if (!o.dflash.empty()) {
                const double m = static_cast<double>(passes);
                std::printf("  %.2f tokens per pass, %.2f positions; per pass: proposals %.1f ms (choice %.1f), model %.1f ms; estimated / real chance:", n / m, static_cast<double>(checked) / m, s.propose / m, s.choose / m, (writing - s.propose) / m);
                for (const Place& p : place) if (p.seen > 0) std::printf(" %.2f/%.2f (%.0f)", p.chance / p.seen, p.right / p.seen, p.seen);
                std::printf("\n");
            }
            if (profile) { double sum = 0; for (const auto& [name, t2] : fast.profile()) sum += t2; std::printf("  card %.1f ms per token\n", sum / n); for (const auto& [name, t2] : fast.profile()) if (t2 / n > 0.1) std::printf("  %7.2f %s\n", t2 / n, name.c_str()); }
        }
        if (costs)
            for (int n = 1; n < 9; ++n) {
                auto& v = by_rows[n];
                if (v.empty()) continue;
                std::sort(v.begin(), v.end());
                double sum = 0;
                for (double x : v) sum += x;
                std::printf("%d position(s): mean %.1f ms, median %.1f, p90 %.1f (%zu passes)\n", n, sum / static_cast<double>(v.size()), v[v.size() / 2], v[v.size() * 9 / 10], v.size());
            }
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
    return 0;
}
