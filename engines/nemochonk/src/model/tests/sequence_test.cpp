// Whole passes on a tiny random model. usage: sequence_test <scratch directory>
// The equality tests compare the library with itself, bit for bit. Only against_oracle() has expected
// values from other code (see oracle.h for its limits).
#include <algorithm>

#include "check.h"
#include "eng/model/trace.h"
#include "oracle.h"

using namespace eng::model;
namespace fs = std::filesystem;

static fs::path g_dir;

// The synthetic file kept in memory: a replacement reader, and much faster than opening it each time.
struct MemoryReader : FileReader {
    std::string bytes = read_file(g_dir / "synthetic.gguf");
    using FileReader::read;
    void read(std::span<const FileRead> reads) override {
        for (const FileRead& r : reads) std::memcpy(r.out, bytes.data() + r.offset, r.size);
    }
};

using Tokens = std::vector<std::int32_t>;

static Tokens random_tokens(int n, unsigned seed) {
    std::mt19937 rng(seed);
    Tokens t(n);
    for (auto& v : t) v = static_cast<std::int32_t>(rng() % 50);
    return t;
}

// Runs tokens[state.size() .. end) in passes of the given sizes, cycling, and appends all logits.
static void advance(Transformer& m, State& s, const Tokens& tokens, std::size_t end, std::vector<int> sizes, std::vector<float>& logits) {
    for (std::size_t k = 0; static_cast<std::size_t>(s.size()) < end; ++k) {
        const std::size_t at = static_cast<std::size_t>(s.size());
        const std::size_t n = std::min<std::size_t>(sizes[k % sizes.size()], end - at);
        const Output o = m.forward(s, {&tokens[at], n}, Logits::All);
        logits.insert(logits.end(), o.logits.begin(), o.logits.end());
    }
}

static std::vector<float> run(Transformer& m, const Tokens& tokens, std::vector<int> sizes) {
    State s = m.new_state();
    std::vector<float> logits;
    advance(m, s, tokens, tokens.size(), std::move(sizes), logits);
    return logits;
}

static void batches(Transformer& m) {
    const Tokens tokens = random_tokens(75, 11);
    const std::vector<float> single = run(m, tokens, {1});
    CHECK(single.size() == tokens.size() * 50);
    CHECK(std::all_of(single.begin(), single.end(), [](float v) { return std::isfinite(v); }));
    for (int b = 2; b <= 8; ++b) CHECK(run(m, tokens, {b}) == single);
    CHECK(run(m, tokens, {75}) == single);       // one prefill
    CHECK(run(m, tokens, {31, 1}) == single);    // prefills longer than the window ring, then single tokens
    CHECK(run(m, tokens, {3, 1, 8, 2, 5, 7}) == single);
    // Logits::Last is the last row.
    State s = m.new_state();
    const Output last = m.forward(s, tokens);
    CHECK(std::equal(last.logits.begin(), last.logits.end(), single.end() - 50));
}

// Wrong guesses are decoded, taken back, and the right tokens decoded instead.
static void truncation(Transformer& m, std::size_t step) {
    const Tokens tokens = random_tokens(60, 12), wrong = random_tokens(60, 13);
    const std::vector<float> expected = run(m, tokens, {1});
    // Every length around the first groups, the filling of the ring (window 8 + 15) and its wrap-around.
    for (std::size_t at = 0; at + 8 < tokens.size(); at += step) {
        State s = m.new_state();
        std::vector<float> logits;
        advance(m, s, tokens, at, {8}, logits);
        for (int back = 1; back <= 8; ++back) {  // keep 8 - back of 8 speculated tokens
            State t = s;
            Tokens guess(tokens.begin() + at, tokens.begin() + at + 8);
            for (int i = 8 - back; i < 8; ++i) guess[i] = wrong[at + i];
            m.forward(t, guess, Logits::None);
            t.truncate(static_cast<std::int64_t>(at) + 8 - back);
            std::vector<float> after;
            advance(m, t, tokens, std::min(at + 20, tokens.size()), {back, 3}, after);
            const std::size_t from = (at + 8 - back) * 50;
            CHECK(std::equal(after.begin(), after.end(), expected.begin() + from));
        }
        // One token at a time, then back twice in a row: 8, then 8 more.
        if (at >= 16) {
            State t = s;
            t.truncate(static_cast<std::int64_t>(at) - 8);
            t.truncate(static_cast<std::int64_t>(at) - 16);
            std::vector<float> after;
            advance(m, t, tokens, at, {1, 5}, after);
            CHECK(std::equal(after.begin(), after.end(), expected.begin() + (at - 16) * 50));
        }
    }
    State s = m.new_state();
    std::vector<float> logits;
    advance(m, s, tokens, 40, {8}, logits);
    CHECK(s.min_size() == 24);
    CHECK_THROWS(s.truncate(23), std::out_of_range, "minimum 24");
    CHECK_THROWS(s.truncate(41), std::out_of_range, "cannot truncate");
    s.truncate(30);
    CHECK(s.min_size() == 24);  // the ring still holds rows of the 40 positions reached
    s.truncate(0);
    logits.clear();
    advance(m, s, tokens, tokens.size(), {8}, logits);
    CHECK(logits == expected);
}

static void against_oracle(const eng::gguf::Model& gguf, const Synthetic& syn) {
    const Tokens tokens = random_tokens(60, 14);
    const auto wrap = [](void (*quantise)(float*, int, int), int group) {
        return [=](Oracle::Vec& v) {
            std::vector<float> f;
            for (double x : v) f.push_back(static_cast<float>(x));
            quantise(f.data(), static_cast<int>(f.size()), group);
            v.assign(f.begin(), f.end());
        };
    };
    for (const ActQuant mode : {ActQuant::Off, ActQuant::Cache}) {
        Options opt;
        opt.act_quant = mode;
        Transformer m(gguf, opt);
        Oracle o{syn, {}, {}, {}};
        if (mode == ActQuant::Cache) {
            o.window_quant = wrap(act_quant_fp8, 32);
            o.kv_quant = wrap(act_quant_fp4_e4m3, 16);
            o.index_quant = wrap(act_quant_fp4_pow2, 32);
        }
        const Oracle::Rows expected = o.run({tokens.begin(), tokens.end()});
        const std::vector<float> got = run(m, tokens, {5});
        double worst = 0, size = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            worst = std::max(worst, std::fabs(got[i] - expected[i / 50][i % 50]));
            size = std::max(size, std::fabs(expected[i / 50][i % 50]));
        }
        std::printf("oracle, act_quant %d: largest logit %.3f, largest difference %.2e\n", static_cast<int>(mode), size, worst);
        CHECK(worst < 2e-5 * size);
    }
}

// Expected values from an unrelated implementation.
static void against_llama_cpp() {
#include "fixtures_llama.inc"
    Synthetic syn;
    syn.bf16 = false;
    syn.index_heads = 16;  // with few heads many scores are exactly 0, and ties are broken differently
    const fs::path file = g_dir / "synthetic_f32.gguf";
    syn.write(file);
    const auto gguf = eng::gguf::Model::open(file);
    Options opt;
    opt.act_quant = ActQuant::Off;  // llama.cpp has no counterpart
    Transformer m(gguf, opt);
    Tokens tokens;
    for (int j = 1; j <= 60; ++j) tokens.push_back((17 * j + 3 * j * j) % 50);
    const std::vector<float> got = run(m, tokens, {8});
    double worst = 0;
    for (const ReferenceRow& r : llama_rows)
        for (int i = 0; i < 50; ++i) worst = std::max<double>(worst, std::fabs(got[r.position * 50 + i] - r.logits[i]));
    std::printf("llama.cpp: largest difference %.2e\n", worst);
    CHECK(worst < 1e-4);
}

// Every part of the model must be able to change the result, or the tests above prove nothing about it.
static void hooks_and_modes(const eng::gguf::Model& gguf, const Synthetic& syn) {
    const Tokens tokens = random_tokens(40, 15);
    const auto with = [&](Options opt) {
        Transformer m(gguf, opt);
        return run(m, tokens, {8});
    };
    const std::vector<float> cache = with({}), off = with({.act_quant = ActQuant::Off}), full = with({.act_quant = ActQuant::Full});
    CHECK(cache != off && cache != full && off != full);
    CHECK(with({.threads = 1}) == cache && with({.threads = 3}) == cache);
    CHECK(with({.skip_engram = true}) != cache);

    Transformer m(gguf);
    int routes = 0, selections = 0, limited = 0, tensors = 0;
    double weight = 0;
    m.hooks().routing = [&](const RoutingEvent& e) {
        routes += static_cast<int>(e.positions);
        for (float w : e.weights) weight += w;
        CHECK(e.per_position == 3 && e.experts.size() == static_cast<std::size_t>(e.positions * 3) && e.weights.size() == e.experts.size());
    };
    m.hooks().selection = [&](const SelectionEvent& e) {
        ++selections;
        const std::int64_t visible = (e.position + 1) / syn.ratios[e.layer];
        limited += visible > syn.top_k;
        CHECK(static_cast<std::int64_t>(e.compressed.size()) == std::min<std::int64_t>(visible, syn.top_k));
        CHECK(e.compressed.empty() || e.compressed.back() < visible);
    };
    std::vector<float> layer_in;
    m.hooks().tensor = [&](const TensorEvent& e) {
        ++tensors;
        if (std::string(e.name) == "layer_in" && e.layer == 7) {
            const std::int64_t size = e.shape.begin()[0] * e.shape.begin()[1] * e.shape.begin()[2];
            layer_in.assign(e.data, e.data + size);
        }
    };
    State s = m.new_state();
    const int layers[1] = {7};
    const Output o = m.forward(s, tokens, Logits::None, layers);
    CHECK(o.logits.empty() && o.captured.size() == 1 && o.captured[0].size() == 40u * 64);
    CHECK(routes == 40 * 9 && std::fabs(weight - 1.5 * routes) < 1e-3 * routes);
    CHECK(selections == 40 * 5 && limited > 0 && tensors > 0);
    double worst = 0;
    for (int i = 0; i < 40; ++i)
        for (int d = 0; d < 64; ++d) {
            double mean = 0;
            for (int j = 0; j < 4; ++j) mean += layer_in[(i * 4 + j) * 64 + d] / 4.0;
            worst = std::max(worst, std::fabs(mean - o.captured[0][i * 64 + d]));
        }
    CHECK(worst < 1e-5);

    State t = m.new_state();
    CHECK_THROWS(m.forward(t, Tokens{50}), std::out_of_range, "vocabulary");
    CHECK_THROWS(m.forward(t, Tokens{}), std::invalid_argument, "no token");
    CHECK(t.size() == 0);
}

// A provider that counts, in place of the file one.
static void provider(const eng::gguf::Model& gguf) {
    struct Counting : ExpertProvider {
        std::unique_ptr<FileExpertProvider> files;
        std::vector<std::int32_t> asked;
        int gets = 0;
        void request(int, std::span<const std::int32_t> e) override { asked.assign(e.begin(), e.end()); }
        ExpertWeights get(int layer, int expert) override {
            CHECK(std::find(asked.begin(), asked.end(), expert) != asked.end());
            ++gets;
            return files->get(layer, expert);
        }
    };
    const auto p = std::make_shared<Counting>();
    p->files = std::make_unique<FileExpertProvider>(gguf, std::make_shared<CachedFileReader>(gguf));
    Options opt;
    opt.experts = p;
    Transformer m(gguf, opt), plain(gguf);
    const Tokens tokens = random_tokens(16, 16);
    CHECK(run(m, tokens, {8}) == run(plain, tokens, {8}));
    CHECK(p->gets >= 2 * 9 * 3 && p->gets <= 2 * 9 * 8);  // the union of a batch, each expert once
}

// The bytes of a trace, read back from the written specification of the ERT1 format.
static void trace(const eng::gguf::Model& gguf) {
    const fs::path file = g_dir / "routing.ert";
    const Tokens tokens = random_tokens(13, 17);
    Transformer m(gguf);
    RoutingTrace trace(file, m.config());
    std::string expected = "ERT1";
    for (std::uint32_t v : {9u, 8u, 3u}) GgufBuilder::put(expected, v);
    std::uint32_t pass = 0;
    m.hooks().routing = [&](const RoutingEvent& e) {
        trace.add(e);
        GgufBuilder::put(expected, pass);
        GgufBuilder::put(expected, static_cast<std::uint16_t>(e.layer));
        GgufBuilder::put(expected, static_cast<std::uint16_t>(e.positions));
        for (std::size_t i = 0; i < e.experts.size(); ++i) {
            GgufBuilder::put(expected, static_cast<std::uint16_t>(e.experts[i]));
            GgufBuilder::put(expected, e.weights[i]);
        }
    };
    State s = m.new_state();
    m.forward(s, {tokens.data(), 8});
    pass = 1;
    m.forward(s, {tokens.data() + 8, 5});
    trace.close();
    CHECK(read_file(file) == expected);
    CHECK(expected.size() == 16 + 9 * (8 + 8 * 3 * 6) + 9 * (8 + 5 * 3 * 6));
    State t = m.new_state();
    CHECK_THROWS(m.forward(t, tokens), std::invalid_argument, "at most 8");
}

int main(int argc, char** argv) {
    g_dir = argc > 1 ? argv[1] : ".";
    return run_tests([] {
        Synthetic syn;
        const fs::path file = g_dir / "synthetic.gguf";
        syn.write(file);
        const auto gguf = eng::gguf::Model::open(file);
        for (const ActQuant mode : {ActQuant::Cache, ActQuant::Off, ActQuant::Full}) {
            Options opt;
            opt.act_quant = mode;
            opt.files = std::make_shared<MemoryReader>();
            opt.threads = 1;  // faster than several on matrices this small; hooks_and_modes() compares both
            Transformer m(gguf, opt);
            batches(m);
            truncation(m, mode == ActQuant::Cache ? 1 : 7);
        }
        against_oracle(gguf, syn);
        against_llama_cpp();
        hooks_and_modes(gguf, syn);
        provider(gguf);
        trace(gguf);
    });
}
