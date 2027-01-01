// nemo_check FILE.gguf [--usage FILE] [--gib X] [--exact] [--mtp] [--validation] [--tokens N] : hidden rows and logits of the
// fast version against the reference, in batches of several sizes, with a return in time and the draft layer.
// --text FILE --from N: reads the first N tokens of a text, then compares the --tokens that follow (long contexts).
// --groups: those N tokens by read().
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>

#include "eng/nemo/fast.h"
#include "eng/tok/tokenizer.h"

using namespace eng;

namespace {
double gap(std::span<const float> a, std::span<const float> b) {   // relative distance
    double d = 0, s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += (double{a[i]} - b[i]) * (double{a[i]} - b[i]), s += double{b[i]} * b[i];
    return std::sqrt(d / s);
}
int best(std::span<const float> l) { return static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin()); }
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string path, text;
    std::size_t from = 0;
    bool groups = false;
    nemo::FastOptions o;
    o.context = 4096;
    std::size_t limit = 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--usage") o.usage = argv[++i];
        else if (a == "--gib") o.expert_gib = std::stod(argv[++i]);
        else if (a == "--exact") o.exact_inputs = true;
        else if (a == "--validation") o.validation = true;
        else if (a == "--mtp") o.mtp = true;
        else if (a == "--groups") groups = true;
        else if (a == "--text") text = argv[++i];
        else if (a == "--from") from = std::stoul(argv[++i]);
        else if (a == "--context") o.context = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        else if (a == "--tokens") limit = std::stoul(argv[++i]);
        else path = a;
    }
    try {
        const auto model = gguf::Model::open(path, {}, std::nullopt, {.keep_cached = true});
        const tok::Tokenizer words(model.metadata());
        std::vector<std::int32_t> t{words.bos()};
        for (auto v : words.encode("The capital of France is Paris. It is the largest city in France and one of the most visited places in the world.", false)) t.push_back(v);
        if (!text.empty()) {
            std::ifstream f(text, std::ios::binary);
            const std::string all{std::istreambuf_iterator<char>(f), {}};
            t = {words.bos()};
            for (auto v : words.encode(all, false)) t.push_back(v);
            if (t.size() < from + limit) throw std::runtime_error("the text is too short: " + std::to_string(t.size()) + " tokens");
        }
        const std::vector<std::int32_t> before(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(from));
        t.erase(t.begin(), t.begin() + static_cast<std::ptrdiff_t>(from));
        t.resize(std::min(t.size(), limit));
        const std::size_t n = t.size(), V = 262144, D = 3072;
        if (groups) {                                      // one after the other: both do not fit in the RAM together
            std::vector<float> l, h;
            {
                nemo::Fast fast(model, o);
                if (!fast.read(before)) throw std::runtime_error("read() is not available here");
                for (std::size_t at = 0; at < n; at += 8) {
                    const auto k = static_cast<std::uint32_t>(std::min<std::size_t>(8, n - at));
                    const auto some = fast.forward(std::span(t).subspan(at, k), k);
                    l.insert(l.end(), some.begin(), some.end());
                    const auto rows = fast.hidden(static_cast<std::uint32_t>(from + at), k);
                    h.insert(h.end(), rows.begin(), rows.end());
                }
            }
            std::printf("read, now the reference\n");
            nemo::Reference ref(model);
            nemo::State s = ref.new_state();
            const auto t0 = std::chrono::steady_clock::now();
            for (std::size_t i = 0; i < before.size(); i += 64) {
                (void)ref.forward(s, std::span(before).subspan(i, std::min<std::size_t>(64, before.size() - i)), false);
                if (i % 256 == 0) std::printf("reference: %zu, %.0f s\n", i + 64, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            const auto right = ref.forward(s, t, true);
            int bad = 0;
            for (std::size_t p = 0; p < n; ++p) {
                const std::span<const float> a(&l[p * V], V), b(&right.logits[p * V], V);
                const double g = gap(a, b);
                const bool same = best(a) == best(b);
                bad += !same || !(g < 0.15);
                std::printf("%2zu  hidden %.5f  logits %.5f  best %d %s\n", p, gap({&h[p * D], D}, {&right.hidden[p * D], D}), g, best(a), same ? "same" : "DIFFERENT");
            }
            std::printf(bad ? "%d DIFFERENCES\n" : "all the same\n", bad);
            return bad != 0;
        }
        nemo::Fast fast(model, o);
        std::printf("%u experts on the card\n", fast.experts_on_card());
        nemo::Reference ref(model);
        nemo::State s = ref.new_state();
        const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        double t0 = now();
        for (std::size_t i = 0; i < before.size(); i += 8) (void)fast.forward(std::span(before).subspan(i, std::min<std::size_t>(8, before.size() - i)));
        if (from) std::printf("%zu tokens read, %.1f tok/s\n", from, static_cast<double>(from) / (now() - t0));
        t0 = now();
        for (std::size_t i = 0; i < before.size(); i += 64) {
            (void)ref.forward(s, std::span(before).subspan(i, std::min<std::size_t>(64, before.size() - i)), false);
            if (i % 512 == 0) std::printf("reference: %zu, %.0f s\n", i, now() - t0);
        }
        const auto right = ref.forward(s, t, true);
        int bad = 0;
        const auto compare = [&](const char* what, std::size_t p, std::span<const float> h, std::span<const float> l, const nemo::Output& r, std::size_t row) {
            const std::span<const float> rl(&r.logits[row * V], V);
            const double a = h.empty() ? 0 : gap(h, {&r.hidden[row * D], D}), b = gap(l, rl);
            const bool same = best(l) == best(rl);
            bad += !same || !(b < 0.15);
            std::printf("%s %2zu  hidden %.5f  logits %.5f  best %d %s\n", what, p, a, b, best(l), same ? "same" : "DIFFERENT");
        };
        std::size_t at = 0;
        const std::size_t sizes[] = {1, 3, 8, 2, 5, 8, 8, 8};
        for (std::size_t i = 0; at < n; ++i) {
            const std::size_t k = std::min(sizes[i % 8], n - at);
            if (i == 2 && k >= 3) {                      // read wrong tokens, then go back
                const std::vector<std::int32_t> wrong(k, 1000);
                (void)fast.forward(wrong, 1);
                fast.truncate(static_cast<std::uint32_t>(from + at));
            }
            const auto l = fast.forward(std::span(t).subspan(at, k), static_cast<std::uint32_t>(k));
            const std::vector<float> copy(l.begin(), l.end());
            const auto h = fast.hidden(static_cast<std::uint32_t>(from + at), static_cast<std::uint32_t>(k));
            for (std::size_t p = 0; p < k; ++p) compare("model", at + p, {&h[p * D], D}, {&copy[p * V], V}, right, at + p);
            const std::size_t pairs = std::min(k, n - 1 - at);
            if (pairs && o.mtp) {
                const std::span<const std::int32_t> next(&t[at + 1], pairs);
                const auto d = ref.draft(s, std::span(right.hidden).subspan(at * D, pairs * D), next);
                compare("draft", at + pairs - 1, {}, fast.draft(static_cast<std::uint32_t>(from + at), next), d, pairs - 1);
                if (at + pairs == n - 1) {               // a second proposal from the first
                    const std::int32_t g = best(std::span(d.logits).last(V));
                    const auto e = ref.draft(s, std::span(d.hidden).last(D), std::span(&g, 1));
                    // its row of the ring is only free once the model has read less than that position
                    if (from + at + pairs >= fast.size()) compare("draft2", at + pairs, {}, fast.draft(static_cast<std::uint32_t>(from + at + pairs), std::span(&g, 1)), e, 0);
                }
            }
            at += k;
        }
        for (const auto& m : fast.validation_messages()) std::printf("validation: %s\n", m.c_str()), ++bad;
        std::printf(bad ? "%d DIFFERENCES\n" : "all the same\n", bad);
        return bad != 0;
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}
