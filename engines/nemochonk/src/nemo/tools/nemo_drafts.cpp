// Drafters compared on the same answers, written once by the model and then replayed by each of them.
//   nemo_drafts MODEL DRAFT TEXT QUESTIONS ANSWERS --record [--tokens N] [--effort low]
//   nemo_drafts MODEL DRAFT TEXT QUESTIONS ANSWERS [--floor X] [--passes FILE.csv] [--only N]
// QUESTIONS: one per line, "family|question". TEXT: what stands before them, 24,000 bytes of it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

#include "../capi/engine.h"

using namespace eng::nemo;

namespace {
struct Total {
    double tokens = 0, passes = 0, ms = 0, draft = 0, model = 0, rows = 0, card = 0, uses = 0, uncut = 0, guessed = 0;
    void add(const Total& o) { tokens += o.tokens, passes += o.passes, ms += o.ms, draft += o.draft, model += o.model, rows += o.rows, card += o.card, uses += o.uses, uncut += o.uncut, guessed += o.guessed; }
    void print(const char* name) const {
        std::printf("  %-22s %5.1f tok/s  %.2f kept (%.2f uncut) of %.2f read, %.1f ms per pass (draft %.1f, model %.1f), %.0f %% on the card, %.0f tokens\n", name, 1e3 * tokens / ms, tokens / passes, uncut / guessed,
                    rows / passes, ms / passes, draft / passes, model / passes, 100 * card / uses, tokens);
    }
};
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 6) return std::puts("nemo_drafts MODEL DRAFT TEXT QUESTIONS ANSWERS [--record] ..."), 2;
    bool record = false;
    std::uint32_t tokens = 400;
    std::size_t only = ~std::size_t{0};
    float floor = 0.35f;
    std::string passes, effort = "low";
    for (int i = 6; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--record") { record = true; continue; }
        if (i + 1 >= argc) throw std::invalid_argument(k);
        const std::string v = argv[++i];
        if (k == "--tokens") tokens = std::stoul(v);
        else if (k == "--effort") effort = v;
        else if (k == "--floor") floor = std::stof(v);
        else if (k == "--passes") passes = v;
        else if (k == "--only") only = std::stoul(v);
        else throw std::invalid_argument(k);
    }
    const auto lines = [](const char* p) {
        std::ifstream in(p, std::ios::binary);
        std::vector<std::string> out;
        for (std::string s; std::getline(in, s);) { while (!s.empty() && s.back() == '\r') s.pop_back(); if (!s.empty()) out.push_back(s); }
        return out;
    };
    std::vector<std::pair<std::string, std::string>> asks;
    for (const auto& s : lines(argv[4])) asks.push_back({s.substr(0, s.find('|')), s.substr(s.find('|') + 1)});
    asks.resize(std::min(asks.size(), only));
    std::vector<std::vector<std::int32_t>> answers;
    if (!record) for (const auto& s : lines(argv[5])) { std::stringstream in(s); answers.emplace_back(std::istream_iterator<std::int32_t>(in), std::istream_iterator<std::int32_t>()); }
    if (!record && answers.size() < asks.size()) throw std::runtime_error("answers are missing");
    std::ifstream f(argv[3], std::ios::binary);
    std::string first{std::istreambuf_iterator<char>(f), {}};
    first.resize(std::min<std::size_t>(first.size(), 24000));
    while (!first.empty() && (static_cast<unsigned char>(first.back()) & 0xC0) == 0x80) first.pop_back();
    if (!first.empty() && static_cast<unsigned char>(first.back()) >= 0xC0) first.pop_back();

    FastOptions o;
    o.screen = 12, o.context = 131072;
    const auto t0 = std::chrono::steady_clock::now();
    Engine engine(argv[1], {}, argv[2], o, true);
    const auto card = engine.fast().video_memory();
    std::printf("%s\n  loaded in %.0f s, drafter %.0f MB of video memory, %u experts on the card, %.2f GB used\n", argv[2], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                static_cast<double>(engine.fast().draft_memory()) / 1e6, engine.fast().experts_on_card(), static_cast<double>(card.used) / 1e9);
    std::fflush(stdout);
    const std::string settings = "{\"reasoning_effort\": \"" + effort + "\"}";
    const auto run = [&](std::size_t q) {
        const Engine::Piece prompt[] = {{"<s>", true}, {"[SYSTEM_PROMPT]", true}, {first, false}, {"[/SYSTEM_PROMPT]", true}, {"[MODEL_SETTINGS]", true}, {settings, false}, {"[/MODEL_SETTINGS]", true}, {"[INST]", true}, {asks[q].second, false}, {"[/INST]", true}};
        Engine::Ask ask;
        ask.temperature = 1, ask.seed = 100 + q, ask.max_tokens = tokens;
        if (!record) ask.max_tokens = static_cast<std::uint32_t>(answers[q].size()), engine.script = answers[q];
        std::string said;
        eng_finish end{};
        engine.generate(prompt, ask, [&](int, std::string_view s) { said += s; return true; }, end);
        return said;
    };
    if (record) {
        std::ofstream out(argv[5], std::ios::binary), text(std::string(argv[5]) + ".txt", std::ios::binary);
        for (std::size_t q = 0; q < asks.size(); ++q) {
            const std::string said = run(q);
            for (std::int32_t t : engine.written) out << t << ' ';
            out << '\n', text << "## " << asks[q].first << ": " << asks[q].second << "\n" << said << "\n\n";
            std::printf("  %s: %zu tokens\n", asks[q].first.c_str(), engine.written.size()), std::fflush(stdout);
        }
        return 0;
    }
    std::ofstream csv;
    if (!passes.empty()) csv.open(passes), csv << "round,question,pass,rows,kept,ms,draft,model,right,chances\n";
    // What a pass costs by the rows it reads: a + b rows, from all the passes so far.
    double sn = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    std::vector<std::vector<Engine::Guess>> seen;
    for (int round = 0; round < 2; ++round) {
        engine.floor = floor;
        std::map<std::string, Total> by;
        std::vector<std::string> order;
        Total all;
        for (std::size_t q = 0; q < asks.size(); ++q) {
            run(q);
            Total t;
            const auto cycles = engine.last_cycles(1u << 20);
            for (std::size_t i = 0; i < cycles.size(); ++i) {
                const auto& c = cycles[i];
                t.tokens += c.kept, ++t.passes, t.ms += c.ms, t.draft += c.draft, t.model += c.model, t.rows += c.rows, t.card += static_cast<double>(c.card), t.uses += static_cast<double>(c.card + c.processor);
                sn += 1, sx += c.rows, sy += c.ms, sxx += double(c.rows) * c.rows, sxy += c.rows * c.ms;
                if (i >= engine.guesses.size()) continue;  // the last place has nothing to guess
                const auto& g = engine.guesses[i];
                std::size_t right = 0;
                while (right < g.size() && g[right].right) ++right;
                if (g.size() == 7) t.uncut += static_cast<double>(right + 1), ++t.guessed;
                if (csv) { csv << round << ',' << q << ',' << i << ',' << c.rows << ',' << c.kept << ',' << c.ms << ',' << c.draft << ',' << c.model << ',' << right << ','; for (const auto& x : g) csv << x.chance << ' '; csv << '\n'; }
                if (!round) seen.push_back(g);
            }
            if (!by.contains(asks[q].first)) order.push_back(asks[q].first);
            by[asks[q].first].add(t), all.add(t);
        }
        std::printf("round %d, cut under %.2f\n", round + 1, floor);
        for (const auto& name : order) by[name].print(name.c_str());
        all.print("all");
        const double b = (sn * sxy - sx * sy) / (sn * sxx - sx * sx), a = (sy - b * sx) / sn;
        std::printf("  a pass costs %.1f ms + %.1f per row; ", a, b);
        float best = floor;
        double most = 0;
        for (float f_ = 0.05f; f_ < 0.96f; f_ += 0.05f) {
            double got = 0, cost = 0;
            for (const auto& g : seen) {
                float whole = 1;
                std::size_t n = 0, right = 0;
                while (n < g.size() && (whole *= g[n].chance) >= f_) ++n;
                while (right < n && g[right].right) ++right;
                got += static_cast<double>(right + 1), cost += a + b * static_cast<double>(n + 1);
            }
            std::printf("%.2f: %.1f  ", f_, 1e3 * got / cost);
            if (got / cost > most) most = got / cost, best = f_;
        }
        std::printf("tok/s expected\n");
        if (!round) floor = best;
        std::fflush(stdout);
    }
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
