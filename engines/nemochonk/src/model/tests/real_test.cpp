// The released weights. usage: real_test <shard directory> <header directory> <engram file>
// Runs the first layers for which complete files exist, at most nine. Exit code 77 = skipped.
// Independent expectations: the metadata values published in DeepSeek's config.json and properties of
// the hash primes. The rest compares the library with itself on real weights.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>

#include "check.h"
#include "eng/model/transformer.h"
#include "real_model.h"

using namespace eng::model;

static RealModel g_real;

static bool is_prime(std::uint64_t n) {
    for (std::uint64_t d = 2; d * d <= n; ++d)
        if (n % d == 0) return false;
    return n > 1;
}

static void config() {
    const Config c = Config::from_gguf(g_real.gguf);
    CHECK(c.n_layers == 40 && c.dim == 5120 && c.vocab == 129280 && c.n_heads == 64 && c.head_dim == 512 && c.rope_dim == 64);
    CHECK(c.q_rank == 1280 && c.o_groups == 8 && c.o_rank == 1024 && c.window == 128 && c.norm_eps == 1e-20f);
    CHECK(c.index_heads == 32 && c.index_head_dim == 128 && c.index_top_k == 512);
    CHECK(c.candidate_source == 20 && c.candidate_blocks == 2048 && c.candidate_block_size == 8);
    CHECK(c.rope_base == 10000 && c.compress_rope_base == 160000 && c.yarn_factor == 16 && c.yarn_original_ctx == 65536);
    CHECK(c.yarn_beta_fast == 32 && c.yarn_beta_slow == 1 && c.hc == 4 && c.sinkhorn_iters == 20 && c.hc_eps == 1e-6f);
    CHECK(c.n_experts == 384 && c.n_active == 6 && c.ffn_dim == 2304 && c.route_scale == 1.5f && c.clamp_expert[39] == 10);
    for (int l = 0; l < 40; ++l) {
        CHECK(c.ratio[l] == (l < 2 ? 0 : l < 20 ? 2 : 1));
        CHECK(c.kv_source[l] == (l < 2 ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20));
        CHECK(c.index_source[l] == (l < 20 ? c.kv_source[l] : l / 4 * 4));
    }

    // engram.py: every bucket count is the next prime above the previous one, starting at 16000000 for each
    // n-gram order and skipping primes already used; config.json gives the rows of each layer.
    const EngramConfig& e = c.engram;
    CHECK(e.layers == std::vector<int>({1, 14}) && e.ngram == 4 && e.heads == 8 && e.head_dim == 256 && e.moduli.size() == 48);
    std::uint64_t offset = 0, rows[2] = {}, last = 15999999;
    for (std::size_t i = 0; i < e.moduli.size(); ++i) {
        // As the used primes are all below, "next unused prime" is simply the next prime.
        do ++last;
        while (!is_prime(last));
        CHECK(e.moduli[i] == last && e.offsets[i] == offset);
        offset += last;
        rows[i / 24] += last;
    }
    CHECK(rows[0] == 384006168 && rows[1] == 384016682);
    CHECK(g_real.gguf.at("per_layer_token_embd.weight").dims[1] == rows[0] + rows[1]);
    CHECK(*std::max_element(e.token_map.begin(), e.token_map.end()) == 99092 - 1);
    const std::uint64_t bound = 9223372036854775807ull / 99092;
    for (std::uint64_t m : e.multipliers) CHECK(m % 2 == 1 && m < bound);
}

static void layers() {
    Options opt;
    opt.layers = std::min(g_real.layers, 9);
    opt.skip_engram = !g_real.engram;
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    auto start = Clock::now();
    Transformer m(g_real.gguf, opt);
    std::printf("%d real layers, engram %s, loaded in %.1f s\n", opt.layers, opt.skip_engram ? "left out" : "on", seconds(start));

    const std::vector<std::int32_t> tokens = {0, 671, 6102, 294, 8760, 344, 11111, 16, 455, 1234, 98765, 13};
    const std::int64_t n = static_cast<std::int64_t>(tokens.size());
    const std::int64_t width = m.config().hc * m.config().dim;
    std::vector<float> last;       // stream after the last layer, all positions
    std::vector<double> rms(opt.layers), worst_sum(opt.layers);
    std::vector<std::set<std::int32_t>> routes(opt.layers);  // distinct experts per layer
    std::int64_t routed = 0;
    m.hooks().tensor = [&](const TensorEvent& e) {
        const std::string name = e.name;
        if (name == "layer_out") {
            const std::int64_t size = e.shape.begin()[0] * width;
            for (std::int64_t i = 0; i < size; ++i) rms[e.layer] += static_cast<double>(e.data[i]) * e.data[i];
            if (e.layer == opt.layers - 1) {
                last.resize(static_cast<std::size_t>(std::max<std::int64_t>(last.size(), (e.first_position + e.shape.begin()[0]) * width)));
                std::copy_n(e.data, size, last.begin() + e.first_position * width);
            }
        } else if (name == "hc_attn_comb" || name == "hc_ffn_comb") {
            for (std::int64_t r = 0; r < e.shape.begin()[0] * 4; ++r) {
                const float* row = e.data + 4 * r;
                worst_sum[e.layer] = std::max(worst_sum[e.layer], std::fabs(static_cast<double>(row[0]) + row[1] + row[2] + row[3] - 1));
            }
        }
    };
    m.hooks().routing = [&](const RoutingEvent& e) {
        routes[e.layer].insert(e.experts.begin(), e.experts.end());
        routed += e.positions;
    };

    State s = m.new_state();
    start = Clock::now();
    m.forward(s, tokens, Logits::None);
    std::printf("prefill of %d tokens: %.1f s\n", static_cast<int>(n), seconds(start));
    const std::vector<float> prefill = last;
    CHECK(std::all_of(prefill.begin(), prefill.end(), [](float v) { return std::isfinite(v); }));
    CHECK(routed == n * opt.layers);
    for (int l = 0; l < opt.layers; ++l) {
        std::printf("layer %d: stream rms %.3f, %d distinct experts, comb rows off 1 by at most %.1e\n", l,
                    std::sqrt(rms[l] / static_cast<double>(n * width)), static_cast<int>(routes[l].size()), worst_sum[l]);
    }

    // Batches of 5 and 4 with a wrong guess taken back, against the prefill, bit for bit.
    last.clear();
    State t = m.new_state();
    m.forward(t, {tokens.data(), 5}, Logits::None);
    const std::int32_t guess[4] = {tokens[5], tokens[6], 77, 78};
    m.forward(t, guess, Logits::None);
    t.truncate(7);
    m.forward(t, {tokens.data() + 7, 4}, Logits::None);
    start = Clock::now();
    m.forward(t, {tokens.data() + 11, 1}, Logits::None);
    std::printf("one token: %.1f s\n", seconds(start));
    CHECK(last == prefill);
}

int main(int argc, char** argv) {
    if (argc < 3 || !argv[1][0]) {
        std::printf("skipped: ENG_MODEL_DIR is empty\n");
        return 77;
    }
    auto real = open_real_model(argv[1], argv[2], argc > 3 ? argv[3] : "");
    if (!real) {
        std::printf("skipped: model files are missing and ENG_TEST_DATA has no headers to stand in\n");
        return 77;
    }
    g_real = std::move(*real);
    return run_tests([] {
        config();
        if (g_real.layers > 0) layers();
    });
}
