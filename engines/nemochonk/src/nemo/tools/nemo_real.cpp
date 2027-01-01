// Speed of real answers, drawn as the server draws them: the engine of the DLL, settings taken in turn, several seeds.
//   nemo_real MODEL DRAFT TEXT [--from N] [--length N] [--tokens N] [--rounds N] [--screen X] [--context N] [--threads N] --try NAME:K=V,K=V ...
//   K: temp, draw, trust, floor, all (whole vocabulary for the draft), split, moves, early, window
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>

#include "../capi/engine.h"

using namespace eng::nemo;

int main(int argc, char** argv) try {
    if (argc < 4) return std::puts("nemo_real MODEL DRAFT TEXT ... --try NAME:K=V"), 2;
    struct Try { std::string name; std::map<std::string, float> set; double tokens = 0, passes = 0, ms = 0, rows = 0, reopened = 0, settled = 0; std::vector<double> speed; };
    std::vector<Try> tries;
    std::vector<std::size_t> lengths;
    std::string talk;                                      // questions of one conversation, one per line: no warming up, speed by slices of 50
    std::uint32_t tokens = 200, rounds = 3;
    FastOptions o;
    o.screen = 12, o.context = 131072;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--length") { std::stringstream s(v); for (std::string x; std::getline(s, x, ',');) lengths.push_back(std::stoul(x)); }
        else if (k == "--tokens") tokens = std::stoul(v);
        else if (k == "--rounds") rounds = std::stoul(v);
        else if (k == "--screen") o.screen = std::stof(v);
        else if (k == "--talk") talk = v;
        else if (k == "--context") o.context = std::stoul(v);
        else if (k == "--threads") o.threads = std::stoi(v);
        else if (k == "--try") {
            Try t;
            const auto c = v.find(':');
            t.name = v.substr(0, c);
            if (c != v.npos) { std::stringstream s(v.substr(c + 1)); for (std::string x; std::getline(s, x, ',');) t.set[x.substr(0, x.find('='))] = std::stof(x.substr(x.find('=') + 1)); }
            tries.push_back(t);
        } else throw std::invalid_argument(k);
    }
    if (tries.empty()) throw std::invalid_argument("--try is missing");
    if (lengths.empty()) lengths = {0};
    std::ifstream f(argv[3], std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(f), {}};
    Engine engine(argv[1], {}, argv[2], o, true);
    if (!talk.empty()) {
        std::ifstream in(talk, std::ios::binary);
        std::vector<std::string> questions;
        for (std::string q; std::getline(in, q);) { while (!q.empty() && q.back() == '\r') q.pop_back(); if (!q.empty()) questions.push_back(q); }
        std::string first = text.substr(0, lengths[0]);
        while (!first.empty() && (static_cast<unsigned char>(first.back()) & 0xC0) == 0x80) first.pop_back();
        for (const Try& t : tries) {
            const auto get = [&](const char* k, float d) { const auto at = t.set.find(k); return at == t.set.end() ? d : at->second; };
            engine.floor = get("floor", engine.fast().draft_cut()), engine.draw = get("draw", 0), engine.trust = get("trust", 1);
            std::vector<std::pair<std::string, std::string>> said;
            for (std::size_t q = 0; q < questions.size(); ++q) {
                std::vector<Engine::Piece> p{{"<s>", true}, {"[SYSTEM_PROMPT]", true}, {first, false}, {"[/SYSTEM_PROMPT]", true}, {"[MODEL_SETTINGS]", true}, {"{\"reasoning_effort\": \"high\"}", false}, {"[/MODEL_SETTINGS]", true}};
                for (const auto& [a, b] : said) p.insert(p.end(), {{"[INST]", true}, {a, false}, {"[/INST]", true}, {b, false}, {"</s>", true}});
                p.insert(p.end(), {{"[INST]", true}, {questions[q], false}, {"[/INST]", true}});
                Engine::Ask ask;
                ask.temperature = get("temp", 1), ask.max_tokens = tokens, ask.seed = static_cast<std::uint64_t>(get("seed", 1)) + q;
                std::string answer;
                eng_finish end{};
                engine.generate(p, ask, [&](int kind, std::string_view s) { if (kind == ENG_TEXT_CONTENT) answer += s; return true; }, end);
                said.push_back({questions[q], answer});
                eng_metrics m{};
                engine.metrics(m);
                std::printf("%s, question %zu: %u tokens, %.1f tok/s as the server counts\n", t.name.c_str(), q + 1, end.completion_tokens, m.decode_tps);
                double kept = 0, rows = 0, n = 0, card = 0, uses = 0, copies = 0, from = -1, at = 0, done = 0;
                for (const auto& c : engine.last_cycles(1u << 20)) {
                    if (from < 0) from = c.at - c.ms;
                    kept += c.kept, rows += c.rows, ++n, card += static_cast<double>(c.card), uses += static_cast<double>(c.card + c.processor), copies += static_cast<double>(c.copies), at = c.at;
                    if (kept < 50) continue;
                    done += kept;
                    std::printf("  to %4.0f: %5.1f tok/s  %.2f kept of %.2f, %.1f ms per pass, %.0f %% on the card, %.1f copies per token\n", done, 1e3 * kept / (at - from), kept / n, rows / n, (at - from) / n, 100 * card / uses, copies / kept);
                    kept = rows = n = card = uses = copies = 0, from = at;
                }
                std::fflush(stdout);
            }
        }
        return 0;
    }
    // Exact chance that a proposal stays, place by place, for the three ways to choose it and several temperatures of the drafter.
    static constexpr float cold[] = {0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.1f, 1.25f};
    double seen = 0, best_ = 0, drawn_[7]{}, shared_[7]{}, bins[10][3]{};
    engine.watch = [&](std::size_t place, std::span<const std::pair<std::int32_t, double>> p, const Fast::Choices& f) {
        if (place) return;                                 // the first place: every way sees the same one
        const float top = *std::max_element(f.score.begin(), f.score.end());
        std::vector<double> of(p.size() + f.token.size());
        ++seen;
        for (int k = 0; k < 7; ++k) {
            std::map<std::int32_t, std::pair<double, double>> both;
            for (const auto& [t, w] : p) both[t].first = w;
            double total = 0;
            for (std::size_t i = 0; i < f.token.size(); ++i) total += both[f.token[i]].second = std::exp((f.score[i] - top) / cold[k]);
            double same = 0, gumbel = 0, most = 0, kept = 0;
            for (auto& [t, w] : both) { w.second /= total, same += std::min(w.first, w.second); if (w.second > most) most = w.second, kept = w.first; }
            for (const auto& [t, w] : both) {
                if (!(w.first > 0 && w.second > 0)) continue;
                double s = 0;
                for (const auto& [u, v] : both) s += std::max(v.first / w.first, v.second / w.second);
                gumbel += 1 / s;
            }
            drawn_[k] += same, shared_[k] += gumbel;
            if (k == 4) { best_ += kept; auto& b = bins[std::min(9, static_cast<int>(most * 10))]; ++b[0], b[1] += same, b[2] += kept; }
        }
    };
    const FastOptions usual = engine.fast().tuning();
    static const char* asks[] = {"Explique en français, en deux paragraphes, à quoi sert ce projet.", "Écris une fonction Python qui lit un fichier CSV et rend la moyenne de chaque colonne, puis explique-la.",
                                 "Raconte une courte histoire sur un gardien de phare.", "Donne cinq conseils pour mieux organiser ses notes de travail."};
    for (const std::size_t length : lengths) {
        for (Try& t : tries) t.tokens = t.passes = t.ms = t.rows = t.reopened = t.settled = 0, t.speed.clear();
        for (std::uint32_t r = 0; r <= rounds; ++r)                 // round 0 warms up and is not counted
            for (std::size_t i = 0; i < tries.size(); ++i)
                for (std::size_t q = 0; q < std::size(asks); ++q) {
                    Try& t = tries[(i + r) % tries.size()];
                    const auto get = [&](const char* k, float d) { const auto at = t.set.find(k); return at == t.set.end() ? d : at->second; };
                    Engine::Ask ask;
                    ask.temperature = get("temp", 1), ask.max_tokens = tokens, ask.seed = 1000 * r + q;
                    engine.floor = get("floor", engine.fast().draft_cut()), engine.all_words = get("all", 0) > 0, engine.draw = get("draw", 0), engine.trust = get("trust", 1);
                    auto& now = engine.fast().tuning();
                    now.split = static_cast<int>(get("split", static_cast<float>(usual.split)));
                    now.moves = static_cast<std::uint32_t>(get("moves", static_cast<float>(usual.moves))), now.early = static_cast<std::uint32_t>(get("early", static_cast<float>(usual.early))), now.window = static_cast<std::uint32_t>(get("window", static_cast<float>(usual.window)));
                    std::string first = length ? "Voici un document.\n" + text.substr(0, length) + "\n\n" : "";
                    while (!first.empty() && (static_cast<unsigned char>(first.back()) & 0xC0) == 0x80) first.pop_back();
                    const Engine::Piece prompt[] = {{"<s>", true}, {"[SYSTEM_PROMPT]", true}, {first, false}, {"[/SYSTEM_PROMPT]", true}, {"[MODEL_SETTINGS]", true}, {"{\"reasoning_effort\": \"high\"}", false}, {"[/MODEL_SETTINGS]", true}, {"[INST]", true}, {asks[q], false}, {"[/INST]", true}};
                    eng_finish end{};
                    engine.fast().reset_stats();
                    engine.generate(prompt, ask, [](int, std::string_view) { return true; }, end);
                    if (!r) continue;
                    double ms = 0, rows = 0, kept = 0, n = 0;
                    const auto s = engine.fast().stats();
                    for (const auto& c : engine.last_cycles(tokens)) ms += c.ms, rows += c.rows, kept += c.kept, ++n;
                    t.tokens += kept, t.passes += n, t.ms += ms, t.rows += rows, t.reopened += static_cast<double>(s.reopened), t.settled += static_cast<double>(s.screened);
                    if (ms > 0) t.speed.push_back(1e3 * kept / ms);
                }
        std::printf("text of %zu bytes before the question, %u answers per setting\n", length, rounds * static_cast<unsigned>(std::size(asks)));
        for (const Try& t : tries) {
            const double each = 1e3 * t.tokens / t.ms, n = static_cast<double>(t.speed.size());
            double mean = 0, var = 0, d = 0, dv = 0;
            for (double v : t.speed) mean += v / n;
            for (double v : t.speed) var += (v - mean) * (v - mean) / (n - 1);
            std::vector<double> gap;                       // against the first setting, answer by answer
            for (std::size_t i = 0; i < std::min(t.speed.size(), tries[0].speed.size()); ++i) gap.push_back(std::log(t.speed[i] / tries[0].speed[i]));
            for (double v : gap) d += v / static_cast<double>(gap.size());
            for (double v : gap) dv += (v - d) * (v - d) / static_cast<double>(gap.size() - 1);
            std::printf("%-14s %5.1f tok/s (answers %.1f +- %.1f)  %.2f kept of %.2f read per pass, %.1f ms per pass, %.0f scores again per position  against first %+.1f %% +- %.1f\n", t.name.c_str(), each, mean, 1.96 * std::sqrt(var / n),
                        t.tokens / t.passes, t.rows / t.passes, t.ms / t.passes, t.settled > 0 ? t.reopened / t.settled : 0, 100 * (std::exp(d) - 1), 196 * std::sqrt(dv / static_cast<double>(gap.size())));
        }
        if (seen > 0) {
            std::printf("chance that the first proposal stays, %.0f places: best token %.3f\n", seen, best_ / seen);
            for (int k = 0; k < 7; ++k) std::printf("  drafter at %.2f: drawn %.3f, shared noise %.3f\n", static_cast<double>(cold[k]), drawn_[k] / seen, shared_[k] / seen);
            for (int b = 0; b < 10; ++b) if (bins[b][0] > 0) std::printf("  best candidate at %.1f: %4.0f places, drawn %.3f, best %.3f\n", b / 10.0, bins[b][0], bins[b][1] / bins[b][0], bins[b][2] / bins[b][0]);
        }
        std::fflush(stdout);
    }
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
