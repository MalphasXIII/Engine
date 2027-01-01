// nemo_saved FILE.gguf DFLASH TEXT [--usage FILE] [--from N] : what follows a state put back by restore(), against the first
// time and against a whole second reading, which gives the usual gap (experts change places between readings).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include "eng/nemo/fast.h"
#include "eng/tok/tokenizer.h"

using namespace eng;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> names;
    std::size_t from = 2100;
    nemo::FastOptions o;
    o.context = 131072;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--usage") o.usage = argv[++i];
        else if (a == "--from") from = std::stoul(argv[++i]);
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
        constexpr std::size_t kAfter = 24, kOther = 300;
        if (t.size() < from + kAfter + kOther) throw std::runtime_error("the text is too short");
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
        read(0, from);
        const auto saved = fast.save();
        std::printf("%u positions, state of %.1f MB\n", saved.size, static_cast<double>(saved.data.size()) / 1e6);
        const Run first = after();
        read(from + kAfter, from + kAfter + kOther);
        fast.restore(saved);
        compare("restored", first, after());
        fast.truncate(0);
        read(0, from);
        const Run second = after();
        compare("read again", first, second);
        fast.truncate(0);
        read(0, from);
        compare("third against second", second, after());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
