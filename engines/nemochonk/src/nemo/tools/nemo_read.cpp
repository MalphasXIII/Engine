// nemo_read FILE.gguf DFLASH TEXT [--usage FILE] [--from N] [--speed A,B,..] [--group G] : what follows a text read layer after
// layer by read(), against the same text read 8 tokens at a time, twice for the usual gap. --speed: read() alone, for each length.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <chrono>
#include <sstream>
#include <string>

#include "eng/nemo/fast.h"
#include "eng/tok/tokenizer.h"

using namespace eng;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> names;
    std::size_t from = 2100;
    std::vector<std::size_t> lengths;
    std::uint32_t group = 4096;
    bool profile = false;
    nemo::FastOptions o;
    o.context = 131072;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--usage") o.usage = argv[++i];
        else if (a == "--from") from = std::stoul(argv[++i]);
        else if (a == "--group") group = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        else if (a == "--speed") for (std::stringstream in(argv[++i]); in.good();) { std::string n; std::getline(in, n, ','); lengths.push_back(std::stoul(n)); }
        else if (a == "--profile") profile = true;
        else if (a == "--exact") o.exact_inputs = true;
        else names.push_back(a);
    }
    try {
        if (names.size() != 3) throw std::runtime_error("three files expected");
        o.dflash = names[1];
        const auto model = gguf::Model::open(names[0], {}, std::nullopt, {.keep_cached = true});
        const tok::Tokenizer words(model.metadata());
        std::ifstream f(names[2], std::ios::binary);
        std::vector<std::int32_t> t{words.bos()};
        for (auto v : words.encode(std::string{std::istreambuf_iterator<char>(f), {}}, false)) t.push_back(v);
        constexpr std::size_t kAfter = 24;
        if (t.size() < from + kAfter) throw std::runtime_error("the text is too short");
        nemo::Fast fast(model, o);
        const auto read = [&](std::size_t a, std::size_t b) { for (; a < b; a += 8) (void)fast.forward(std::span(t).subspan(a, std::min<std::size_t>(8, b - a))); };
        struct Run { std::vector<float> logits; std::vector<nemo::Fast::Proposal> draft; };
        const auto after = [&] {
            Run r;
            r.draft = fast.propose(t[from], 7);
            for (std::size_t i = 0; i < kAfter; i += 8) { const auto l = fast.forward(std::span(t).subspan(from + i, 8), 8); r.logits.insert(r.logits.end(), l.begin(), l.end()); }
            return r;
        };
        const auto compare = [&](const char* name, const Run& a, const Run& b) {
            float most = 0, chance = 0;
            std::size_t same = 0, drafts = 0;
            const std::size_t v = a.logits.size() / kAfter;
            for (std::size_t i = 0; i < a.logits.size(); ++i) most = std::max(most, std::abs(a.logits[i] - b.logits[i]));
            for (std::size_t p = 0; p < kAfter; ++p) {
                const auto top = [&](const Run& r) { const auto s = std::span(r.logits).subspan(p * v, v); return std::max_element(s.begin(), s.end()) - s.begin(); };
                same += top(a) == top(b);
            }
            for (std::size_t i = 0; i < std::min(a.draft.size(), b.draft.size()); ++i) drafts += a.draft[i].token == b.draft[i].token, chance = std::max(chance, std::abs(a.draft[i].chance - b.draft[i].chance));
            std::printf("%s: largest logit gap %.4f, same best token %zu/%zu; proposals %zu/%zu the same, chance gap %.4f\n", name, most, same, kAfter, drafts, a.draft.size(), chance);
            for (const Run* r : {&a, &b}) { for (const auto& d : r->draft) std::printf(" %d:%.3f", d.token, d.chance); std::printf("\n"); }
        };
        const auto timed = [&](std::size_t n, std::uint32_t g) {
            fast.truncate(0);
            const auto s0 = fast.bulk_stats();
            const auto t0 = std::chrono::steady_clock::now();
            if (!fast.read(std::span(t).first(n), g)) throw std::runtime_error("read() is not available here");
            const double all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto s = fast.bulk_stats();
            const double uses = static_cast<double>(s.card - s0.card + s.copied - s0.copied + s.processor - s0.processor);
            std::printf("%zu tokens by %u: %.0f ms, %.0f tok/s; waits card %.0f, xeon %.0f of %.0f, choice %.0f, staging %.0f (slot %.0f, carry %.0f); uses card %.1f%%, copied %.1f%% (%llu copies), xeon %.1f%%\n", n, g, all, 1e3 * static_cast<double>(n) / all,
                        s.wait_card - s0.wait_card, s.wait_xeon - s0.wait_xeon, s.xeon - s0.xeon, s.route - s0.route, s.stage - s0.stage, s.wait_slot - s0.wait_slot, s.carry - s0.carry, 100 * static_cast<double>(s.card - s0.card) / uses,
                        100 * static_cast<double>(s.copied - s0.copied) / uses, static_cast<unsigned long long>(s.copies - s0.copies), 100 * static_cast<double>(s.processor - s0.processor) / uses);
        };
        for (const std::size_t n : lengths) for (int turn = 0; turn < 2; ++turn) timed(std::min(n, t.size()), group);
        if (profile) {
            fast.profile(true), timed(std::min(lengths.back(), t.size()), group);
            double all = 0;
            for (const auto& [name, cost] : fast.profile()) all += cost;
            std::printf("card %.0f ms\n", all);
            for (const auto& [name, cost] : fast.profile()) if (cost > all / 100) std::printf("%8.0f ms  %s\n", cost, name.c_str());
            fast.profile(false);
        }
        if (from == 0) return 0;
        fast.truncate(0), read(0, from);
        const Run first = after();
        timed(from, group);
        const Run many = after();
        compare("read() against 8 by 8", first, many);
        fast.truncate(0), read(0, from);
        const Run second = after();
        compare("8 by 8, second time", first, second);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
