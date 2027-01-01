// Weight-free operations. Every expected value here is worked out by hand or from the definition of the
// format, not by the library, unless a comment says otherwise.
#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>

#include "check.h"
#include "eng/model/ops.h"
#include "linear.h"

using namespace eng::model;

static bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

static void norm_and_dot() {
    const float x[2] = {3, 4}, w[2] = {1, 2};
    float y[2];
    rms_norm(x, w, 2, 0, y);  // rms = sqrt(25 / 2)
    CHECK(near(y[0], 3 / std::sqrt(12.5)) && near(y[1], 8 / std::sqrt(12.5)));

    std::mt19937 rng(3);
    std::normal_distribution<float> normal;
    std::vector<float> a(77), b(77);
    for (int i = 0; i < 77; ++i) a[i] = normal(rng), b[i] = normal(rng);
    for (int n : {0, 1, 15, 16, 17, 77}) {
        double plain = 0;
        for (int i = 0; i < n; ++i) plain += static_cast<double>(a[i]) * b[i];
        CHECK(near(dot_plain(a.data(), b.data(), n), plain, 1e-13));
        CHECK(!eng::quant::cpu_features().avx2 || dot_avx2(a.data(), b.data(), n) == dot_plain(a.data(), b.data(), n));
    }
}

static void rope() {
    // Without YaRN: frequency k is base^(-2k / dim).
    const Rope plain(4, 10000, 0, 1, 0, 0);
    CHECK(plain.freqs().size() == 2 && near(plain.freqs()[0], 1) && near(plain.freqs()[1], 0.01));
    float x[4] = {1, 0, 0, 2};
    plain.apply(x, 3);
    CHECK(near(x[0], std::cos(3.0)) && near(x[1], std::sin(3.0)) && near(x[2], -2 * std::sin(0.03)) && near(x[3], 2 * std::cos(0.03)));
    plain.apply(x, 3, true);
    CHECK(near(x[0], 1) && near(x[1], 0) && near(x[2], 0) && near(x[3], 2));

    // The released model: base 160000, 64 rotated elements, factor 16, 65536 original positions.
    // 64 ln(65536 / (32 * 2 pi)) / (2 ln 160000) = 15.45 and 24.71 with 1 turn, so pairs up to 15 keep their
    // frequency, pairs from 25 on are 16 times slower, and pair 20 is half-way: (1 + 1/16) / 2.
    const Rope yarn(64, 160000, 65536, 16, 32, 1);
    const auto f = [](int k) { return std::pow(160000.0, -k / 32.0); };
    CHECK(near(yarn.freqs()[0], 1) && near(yarn.freqs()[15] / f(15), 1) && near(yarn.freqs()[16] / f(16), 1 - 0.1 * 15 / 16));
    CHECK(near(yarn.freqs()[20] / f(20), 17.0 / 32) && near(yarn.freqs()[25] / f(25), 1.0 / 16) && near(yarn.freqs()[31] / f(31), 1.0 / 16));
}

// Nearest entry of a table listed in code order; a tie goes to the even code.
static float nearest(const std::vector<float>& table, float a) {
    std::size_t best = 0;
    for (std::size_t c = 1; c < table.size(); ++c) {
        const float d = std::fabs(a - table[c]), e = std::fabs(a - table[best]);
        if (d < e || (d == e && c % 2 == 0)) best = c;
    }
    return table[best];
}

static void act_quant() {
    // Positive codes of both formats, from their definitions.
    const std::vector<float> fp4 = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    std::vector<float> fp8;
    for (int c = 0; c < 127; ++c)  // 127 is NaN
        fp8.push_back(c < 8 ? std::ldexp(static_cast<float>(c), -9) : std::ldexp(static_cast<float>(8 + c % 8), c / 8 - 10));
    CHECK(fp8.back() == 448);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(0, 1);
    bool ok4 = true, ok8 = true;
    for (int i = 0; i < 100000; ++i) {
        const float a = 6 * u(rng), b = 448 * std::pow(2.0f, -18 * u(rng));
        ok4 = ok4 && round_fp4(a) == nearest(fp4, a) && round_fp4(-a) == -nearest(fp4, a);
        ok8 = ok8 && round_fp8(b) == nearest(fp8, b) && round_fp8(-b) == -nearest(fp8, b);
    }
    CHECK(ok4 && ok8);
    for (std::size_t c = 0; c + 1 < fp4.size(); ++c) CHECK(round_fp4((fp4[c] + fp4[c + 1]) / 2) == fp4[c % 2 == 0 ? c : c + 1]);
    for (std::size_t c = 0; c + 1 < fp8.size(); ++c) CHECK(round_fp8((fp8[c] + fp8[c + 1]) / 2) == fp8[c % 2 == 0 ? c : c + 1]);

    // Power-of-two scale: a peak of 5 needs scale 1 (5 / 6 rounds up to 1); 0.7 becomes 0.5.
    std::vector<float> x(32, 0.0f);
    x[0] = -5, x[1] = 0.7f, x[2] = 0.8f;
    act_quant_fp4_pow2(x.data(), 32);
    CHECK(x[0] == -4 && x[1] == 0.5f && x[2] == 1 && x[3] == 0);
    // e4m3 scale: 5 / 6 = 0.8333 rounds to 0.8125; -5 / 0.8125 = -6.15 clamps to -6; 0.7 / 0.8125 = 0.86 gives 1.
    std::fill(x.begin(), x.end(), 0.0f);
    x[0] = -5, x[1] = 0.7f, x[16] = 12;  // second group: scale 2
    act_quant_fp4_e4m3(x.data(), 32);
    CHECK(x[0] == -4.875f && x[1] == 0.8125f && x[16] == 12);
    // fp8: a peak of 1 gives scale 2^-8 (1/448 rounded up); 1 is 256 and stays exact; 0.3 is 76.8, step 8, so 80.
    std::fill(x.begin(), x.end(), 0.0f);
    x[0] = 1, x[1] = 0.3f;
    act_quant_fp8(x.data(), 32);
    CHECK(x[0] == 1 && x[1] == 80.0f / 256 && x[2] == 0);
}

static void hyper_connections() {
    // For a positive 2x2 matrix [[a b] [c d]] the doubly stochastic limit is known:
    // p = sqrt(ad) / (sqrt(ad) + sqrt(bc)) on the diagonal.
    const float mixes[8] = {0, 1, 0, -1, 0.5f, -1, 2, 0.25f}, scale[3] = {1, 2, 1};
    const float base[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pre[2], post[2], comb[4];
    hc_coefficients(mixes, scale, base, 2, 60, 1e-9f, pre, post, comb);
    CHECK(near(pre[0], 0.5) && near(pre[1], 1 / (1 + std::exp(-1.0))));
    CHECK(near(post[0], 1) && near(post[1], 2 / (1 + std::exp(2.0))));
    const double ad = std::exp((0.5 + 0.25) / 2), bc = std::exp((-1 + 2.0) / 2), p = ad / (ad + bc);
    CHECK(near(comb[0], p) && near(comb[1], 1 - p) && near(comb[2], 1 - p) && near(comb[3], p));

    // Released sizes: 4 copies, 20 iterations, eps 1e-6. Sums only approach 1; columns are done last.
    std::mt19937 rng(9);
    std::normal_distribution<float> normal(0, 2);
    std::vector<float> m(24), zero(24);
    for (float& v : m) v = normal(rng);
    const float one[3] = {1, 1, 1};
    float a[4], b[4], c[16];
    hc_coefficients(m.data(), one, zero.data(), 4, 20, 1e-6f, a, b, c);
    for (int i = 0; i < 4; ++i) {
        CHECK(near(c[i] + c[4 + i] + c[8 + i] + c[12 + i], 1, 3e-6));
        CHECK(near(c[4 * i] + c[4 * i + 1] + c[4 * i + 2] + c[4 * i + 3], 1, 1e-2));
    }

    // Two copies of one value: 10 and 100. New copy k = post[k] * y + comb[0][k] * 10 + comb[1][k] * 100.
    float stream[2] = {10, 100};
    const float w[2] = {0.5f, 2}, y = 1, q[2] = {3, 7}, mix[4] = {1, 2, 3, 4};
    float x;
    hc_collapse(stream, w, 2, 1, &x);
    CHECK(x == 205);
    hc_expand(stream, &y, q, mix, 2, 1);
    CHECK(stream[0] == 3 + 10 + 300 && stream[1] == 7 + 20 + 400);
}

static void indexer() {
    constexpr float none = -std::numeric_limits<float>::infinity();
    using Ids = std::vector<std::int32_t>;
    const std::vector<float> s = {1, 5, 0, 5, none, 2, -3};
    CHECK(select_top_k(s, 3) == Ids({1, 3, 5}));
    CHECK(select_top_k(s, 1) == Ids({1}));  // tie: lower position
    CHECK(select_top_k(s, 10) == Ids({0, 1, 2, 3, 5, 6}));
    CHECK(select_top_k({}, 4).empty());
    using Flags = std::vector<std::uint8_t>;
    // Blocks of 2: maxima 1, 9, 3 and the partial last block, kept in spite of its low score.
    const std::vector<float> t = {1, 0, 9, -1, 3, 3, -5};
    CHECK(select_blocks(t, 2, 2) == Flags({0, 1, 0, 1}));
    CHECK(select_blocks(t, 3, 2) == Flags({0, 1, 1, 1}));
    CHECK(select_blocks(t, 9, 2) == Flags({1, 1, 1, 1}));
    CHECK(select_blocks({}, 9, 2).empty());
}

static void experts() {
    // softplus(ln(e^4 - 1)) = 4 and softplus(ln(e - 1)) = 1, so the scores are 2 and 1.
    const float four = static_cast<float>(std::log(std::exp(4.0) - 1)), one = static_cast<float>(std::log(std::exp(1.0) - 1));
    const std::vector<float> logits = {one, four, one, -50};
    const float bias[4] = {0, -5, 0.5f, 3};  // expert 3 wins on its bias, expert 1 loses on it
    const Route r = route(logits, bias, 2, 1.5f);
    CHECK(r.experts == std::vector<std::int32_t>({3, 2}));
    CHECK(near(r.weights[0], 0, 1e-9) && near(r.weights[1], 1.5));  // the weights ignore the bias
    const float flat[4] = {};
    const Route s = route(logits, flat, 3, 1.5f);
    CHECK(s.experts == std::vector<std::int32_t>({1, 0, 2}));
    CHECK(near(s.weights[0], 0.75) && near(s.weights[1], 0.375) && near(s.weights[2], 0.375));

    const float gate[4] = {1, 20, -30, 1}, up[4] = {2, -20, 20, 3};
    float out[4];
    swiglu(gate, up, 4, 10, out);
    const double silu10 = 10 / (1 + std::exp(-10.0)), silu1 = 1 / (1 + std::exp(-1.0));
    CHECK(near(out[0], 2 * silu1) && near(out[1], -10 * silu10) && near(out[3], 3 * silu1));
    CHECK(near(out[2], 10 * -30 / (1 + std::exp(30.0)), 1e-15));  // the gate has no lower clamp
    swiglu(gate, up, 4, 0, out);
    CHECK(near(out[1], -400));
}

static void engram() {
    EngramConfig e;
    e.layers = {1, 5};
    e.ngram = 3, e.heads = 2, e.head_dim = 1, e.pad_token = 3;
    e.multipliers = {3, 5, 7, 9, 11, 13};
    e.moduli = {7, 11, 13, 17, 19, 23, 29, 31};
    e.offsets = {0, 7, 18, 31, 48, 67, 90, 119};
    e.token_map = {10, 20, 30, 1};
    const std::vector<std::int32_t> tokens = {0, 1, 2};
    std::uint64_t r[4];
    // Position 2, first layer: 30*3 = 90; 90 ^ 20*5 = 90 ^ 100 = 62; 62 ^ 10*7 = 62 ^ 70 = 120.
    engram_rows(e, 0, tokens, 2, r);
    CHECK(r[0] == 62 % 7 && r[1] == 62 % 11 + 7 && r[2] == 120 % 13 + 18 && r[3] == 120 % 17 + 31);
    // Position 0: the pad token 3 stands for the two missing ones. 10*3 = 30; 30 ^ 5 = 27; 27 ^ 7 = 28.
    engram_rows(e, 0, tokens, 0, r);
    CHECK(r[0] == 27 % 7 && r[1] == 27 % 11 + 7 && r[2] == 28 % 13 + 18 && r[3] == 28 % 17 + 31);
    // Position 1, second layer: 20*9 = 180; 180 ^ 10*11 = 180 ^ 110 = 218; 218 ^ 1*13 = 215.
    engram_rows(e, 1, tokens, 1, r);
    CHECK(r[0] == 218 % 19 + 48 && r[1] == 218 % 23 + 67 && r[2] == 215 % 29 + 90 && r[3] == 215 % 31 + 119);

    // One copy, dim 4: rms 1 on both sides, match = (1 + 1 + 1 + 1) / sqrt(4) = 2, gate = sigmoid(sqrt 2).
    float h[4] = {1, 1, 1, 1};
    const float key[4] = {1, 1, 1, 1}, value[4] = {1, 2, 0, 0}, weight[4] = {1, 1, 1, 1}, minus[4] = {-1, -1, -1, -1};
    engram_apply(h, key, value, weight, 1, 4, 1e-20f);
    const double g = 1 / (1 + std::exp(-std::numbers::sqrt2));
    CHECK(near(h[0], 1 + g) && near(h[1], 1 + 2 * g) && h[2] == 1);
    float k[4] = {1, 1, 1, 1};
    engram_apply(k, key, value, minus, 1, 4, 1e-20f);
    CHECK(near(k[0], 2 - g));  // sigmoid(-x) = 1 - sigmoid(x)
}

int main() {
    return run_tests([] {
        norm_and_dot();
        rope();
        act_quant();
        hyper_connections();
        indexer();
        experts();
        engram();
    });
}
