// Written during the review on the target machine, independently of test.cpp: random conversations
// against a model whose next-token law depends on the last tokens, with and without drafts.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>

#include "eng/core/generator.h"

using namespace eng;
using core::Token;

#define CHECK(x) \
    do { \
        if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } \
    } while (0)

static constexpr int kVocab = 12;   // 10: end of thinking, 11: end of turn

static void law(std::span<const Token> s, float* out, unsigned salt) {
    std::uint64_t h = 1469598103934665603ull + salt;
    for (std::size_t i = s.size() > 3 ? s.size() - 3 : 0; i < s.size(); ++i) h = (h ^ static_cast<unsigned>(s[i] + 1)) * 1099511628211ull;
    for (int k = 0; k < kVocab; ++k) out[k] = static_cast<float>((h >> (5 * k)) & 31) / 12.f;
    out[10] = -50;
    out[11] = s.size() > 40 ? 1.f : -50.f;
}

struct Mdl final : core::Model {
    std::vector<Token> t;
    std::int64_t longest = 0;
    std::size_t vocab() const override { return kVocab; }
    std::int64_t context_max() const override { return 400; }
    int max_batch() const override { return 8; }
    std::int64_t size() const override { return static_cast<std::int64_t>(t.size()); }
    std::int64_t min_size() const override { return std::max<std::int64_t>(longest - 16, 0); }
    void truncate(std::int64_t n) override {
        CHECK(n == 0 || (n >= min_size() && n <= size()));
        if (n == 0) longest = 0;
        t.resize(static_cast<std::size_t>(n));
    }
    void set_mode(core::Mode, float) override {}
    void forward(std::span<const Token> in, int rows, std::span<float> out) override {
        CHECK(!in.empty() && in.size() <= 8 && rows <= static_cast<int>(in.size()));
        for (std::size_t i = 0; i < in.size(); ++i) {
            CHECK(in[i] >= 0 && in[i] < kVocab);
            t.push_back(in[i]);
            const auto r = static_cast<std::ptrdiff_t>(i) - static_cast<std::ptrdiff_t>(in.size()) + rows;
            if (r >= 0) law(t, &out[static_cast<std::size_t>(r) * kVocab], 0);
        }
        longest = std::max(longest, size());
    }
};
struct Txt final : core::Text {
    std::vector<std::string> b{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "", ""};
    std::vector<Token> encode_chat(std::span<const core::ChatMessage> m, int) const override {
        std::vector<Token> r;
        for (const auto& x : m) {
            r.push_back(0);
            for (char c : x.content) r.push_back(c - 'a');
        }
        return r;
    }
    const std::string& bytes(Token i) const override { return b.at(static_cast<std::size_t>(i)); }
    bool is_control(Token i) const override { return i >= 10; }
    Token end_of_turn() const override { return 11; }
    Token end_of_thinking() const override { return 10; }
};
// Samples from a law that is wrong on purpose, and reports it in q.
struct Drf final : core::Drafter {
    Mdl& m;
    spec::Sampler s{kVocab};
    explicit Drf(Mdl& x) : m(x) {}
    int max_tokens() const override { return 5; }
    void propose(Token last, int n, const spec::SamplingParams& p, spec::Rng& rng, spec::Draft& out) override {
        auto seq = m.t;
        seq.push_back(last);
        for (int i = 0; i < n; ++i) {
            float l[kVocab], a[kVocab], q[kVocab];
            law(seq, l, 0);
            law(seq, a, 1);
            for (int k = 0; k < kVocab; ++k) l[k] = .7f * l[k] + .3f * a[k];
            const Token t = s.sample(l, p, rng);
            if (p.temperature > 0) {
                s.probabilities(l, p, q);
                out.q.insert(out.q.end(), q, q + kVocab);
            }
            out.tokens.push_back({t, .9f, spec::Source::Model});
            seq.push_back(t);
        }
    }
};
struct Bck final : core::Backend {
    Mdl m;
    Txt t;
    Drf d{m};
    core::Model& model() override { return m; }
    core::Drafter* drafter() override { return &d; }
    const core::Text& text() const override { return t; }
    std::string model_id() const override { return "x"; }
    void fill_metrics(eng_metrics&) const override {}
};

static std::string ask(core::Generator& g, std::vector<core::ChatMessage> m, float temp, std::uint64_t seed, unsigned max,
                       const std::function<void(int)>& each = {}) {
    core::Request r;
    r.messages = std::move(m);
    r.temperature = temp;
    r.seed = seed;
    r.max_tokens = max;
    r.effort = 0;
    std::string out;
    core::Finish f;
    int calls = 0;
    g.generate(r, [&](std::int32_t k, std::string_view s) {
        CHECK(k == ENG_TEXT_CONTENT);
        out += s;
        if (each) each(++calls);
        return true;
    }, f);
    CHECK(f.completion_tokens <= max && out.size() == f.completion_tokens);
    return out;
}

// core_review [seed offset]: other draws of the statistical part.
int main(int argc, char** argv) {
    const std::uint64_t offset = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 0;
    std::mt19937 rng(3);
    Bck a, b;
    core::GeneratorOptions on, off;
    off.speculation = false;
    core::Generator ga(a, on), gb(b, off);

    // Greedy conversations: same text with and without drafts, cancellations included.
    std::vector<core::ChatMessage> talk;
    for (int i = 0; i < 3000; ++i) {
        if (talk.size() > 5 || rng() % 5 == 0) talk.clear();
        std::string q;
        for (unsigned k = 1 + rng() % 12; k; --k) q += static_cast<char>('a' + rng() % 10);
        talk.push_back({ENG_ROLE_USER, q, ""});
        const unsigned max = 1 + rng() % 30;
        const auto x = ask(ga, talk, 0, 1, max), y = ask(gb, talk, 0, 1, max);
        CHECK(x == y);
        talk.push_back({ENG_ROLE_ASSISTANT, x, ""});
        if (rng() % 9 == 0) ask(ga, talk, 0, 1, 25, [&](int n) { if (n == 2) ga.cancel(); });
    }

    // Sampled answers follow the same law: distribution of characters 2 to 4.
    std::map<std::string, double> ca, cb;
    for (std::uint64_t i = 0; i < 200000; ++i) {
        ++ca[ask(ga, {{ENG_ROLE_USER, "abc", ""}}, 1, offset + i + 1, 9).substr(1, 3)];
        ++cb[ask(gb, {{ENG_ROLE_USER, "abc", ""}}, 1, offset + i + 900001, 9).substr(1, 3)];
    }
    double chi = 0, cells = 0, ra = 0, rb = 0;
    const auto add = [&](double p, double q) { chi += (p - q) * (p - q) / (p + q); ++cells; };
    for (const auto& [k, n] : ca) cb.try_emplace(k, 0);
    for (const auto& [k, n] : cb) {
        const double m = ca[k];
        if (n + m >= 20) add(m, n);
        else { ra += m; rb += n; }
    }
    if (ra + rb > 0) add(ra, rb);
    const double z = (chi - (cells - 1)) / std::sqrt(2 * (cells - 1));
    std::printf("law with drafts: %.0f cells, z = %.2f\n", cells, z);
    CHECK(std::fabs(z) < 4);

    // The speed is visible while the answer is being written.
    int seen = 0;
    ask(ga, {{ENG_ROLE_USER, "abcdef", ""}}, 0, 1, 30, [&](int n) {
        eng_metrics m;
        ga.metrics(m);
        CHECK(m.state == ENG_STATE_DECODE);
        if (n > 2) {
            CHECK(m.decode_tps > 0 && m.average_tps > 0);
            ++seen;
        }
    });
    CHECK(seen > 0);
    std::printf("OK\n");
}
