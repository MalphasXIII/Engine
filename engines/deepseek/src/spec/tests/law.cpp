// Independent checks: exact law on a history-dependent toy model, sampler against a naive version, timings.
#include "eng/spec/spec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>

using namespace eng::spec;
#define CHECK(x) \
    do { \
        if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } \
    } while (0)

constexpr int V = 6;
static void row(int a, int b, float* o, int salt) {
    for (int i = 0; i < V; ++i) o[i] = static_cast<float>(std::sin(a * 1.7 + b * 3.1 + i * 2.3 + salt * 5.9) * 2);
}

static std::vector<double> naive(const std::vector<float>& l, const SamplingParams& p) {
    std::vector<std::size_t> o(l.size());
    std::iota(o.begin(), o.end(), std::size_t{0});
    std::stable_sort(o.begin(), o.end(), [&](auto a, auto b) { return l[a] > l[b]; });
    std::vector<double> w(l.size());
    const std::size_t k = p.top_k ? static_cast<std::size_t>(p.top_k) : l.size();
    double total = 0, seen = 0, keep = 0;
    for (std::size_t i = 0; i < k; ++i) total += w[o[i]] = std::exp((static_cast<double>(l[o[i]]) - l[o[0]]) / p.temperature);
    for (std::size_t i = 0; i < k; ++i) {
        const double x = w[o[i]];
        if ((p.top_p < 1 && seen >= total * p.top_p) || x < p.min_p) w[o[i]] = 0;
        seen += x;
        keep += w[o[i]];
    }
    for (auto& x : w) x /= keep;
    return w;
}

// Chi-square of the first three tokens, speculative against the exact product of probabilities.
// kind 0: up to 5 sampled tokens then n-grams; 1: n-grams only; 2: two sampled tokens then n-grams.
static void law(int kind, const SamplingParams& sp) {
    Sampler s(V);
    Rng rng(1234 + static_cast<std::uint64_t>(kind));
    std::vector<double> want(V * V * V), got(V * V * V);
    std::vector<float> l(V), p1(V), p2(V), p3(V);
    row(0, 1, l.data(), 0);
    s.probabilities(l, sp, p1);
    for (int a = 0; a < V; ++a) {
        row(1, a, l.data(), 0);
        s.probabilities(l, sp, p2);
        for (int b = 0; b < V; ++b) {
            row(a, b, l.data(), 0);
            s.probabilities(l, sp, p3);
            for (int c = 0; c < V; ++c)
                want[static_cast<std::size_t>((a * V + b) * V + c)] = double{p1[static_cast<std::size_t>(a)]} * p2[static_cast<std::size_t>(b)] * p3[static_cast<std::size_t>(c)];
        }
    }
    const int runs = 400000;
    std::mt19937 r(7);
    for (int it = 0; it < runs; ++it) {
        int h0 = 0, h1 = 1;
        std::vector<int> out;
        while (out.size() < 3) {
            Draft d;
            const int n = 4 + static_cast<int>(r() % 4), m = kind == 0 ? std::min(n, 5) : kind == 1 ? 0 : 2;
            std::vector<float> logits(static_cast<std::size_t>((n + 1) * V));
            int a = h0, b = h1;
            for (int i = 0; i <= n; ++i) {
                row(a, b, &logits[static_cast<std::size_t>(i * V)], 0);
                if (i == n) break;
                Token t;
                if (i < m) {
                    std::vector<float> q(V), ql(V);
                    row(a, b, ql.data(), kind == 0 ? 1 : 2);
                    s.probabilities(ql, SamplingParams{}, q);
                    t = s.sample(ql, SamplingParams{}, rng);
                    d.q.insert(d.q.end(), q.begin(), q.end());
                    d.tokens.push_back({t, .5f, Source::Model});
                } else {
                    t = (a + 2 * b) % V;
                    d.tokens.push_back({t, .5f, Source::Ngram});
                }
                a = b;
                b = t;
            }
            const auto v = verify(s, logits, d, sp, rng);
            CHECK(v.accepted >= 0 && v.accepted <= n);
            for (int i = 0; i < v.accepted; ++i) {
                out.push_back(d.tokens[static_cast<std::size_t>(i)].id);
                h0 = h1;
                h1 = out.back();
            }
            out.push_back(v.next);
            h0 = h1;
            h1 = v.next;
        }
        ++got[static_cast<std::size_t>((out[0] * V + out[1]) * V + out[2])];
    }
    double x = 0;
    int dof = -1;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double e = want[i] * runs;
        if (e < 1e-6) CHECK(got[i] == 0);
        if (e < 5) continue;
        x += (got[i] - e) * (got[i] - e) / e;
        ++dof;
    }
    const double z = (x - dof) / std::sqrt(2.0 * dof);
    std::printf("law kind %d top_p %.2f temp %.2f: chi2 %.1f dof %d z %.2f\n", kind, sp.top_p, sp.temperature, x, dof, z);
    CHECK(z < 4);
}

int main() {
    for (int k = 0; k < 3; ++k)
        for (const SamplingParams& p : {SamplingParams{}, SamplingParams{1, .8f, 0, 0}, SamplingParams{.6f, .95f, .05f, 4}}) law(k, p);

    std::mt19937 r(3);
    std::normal_distribution<float> g(0, 3);
    for (int it = 0; it < 3000; ++it) {
        const std::size_t n = 1 + r() % 300;
        Sampler s(n);
        std::vector<float> l(n), o(n);
        for (auto& x : l) x = r() % 5 ? g(r) : std::round(g(r));
        const SamplingParams p{.2f + static_cast<float>(r() % 20) / 10, r() % 2 ? 1.f : .05f + static_cast<float>(r() % 90) / 100,
                               r() % 2 ? 0.f : static_cast<float>(r() % 50) / 100, r() % 2 ? 0 : static_cast<int>(1 + r() % n)};
        s.probabilities(l, p, o);
        const auto w = naive(l, p);
        for (std::size_t i = 0; i < n; ++i)
            if (std::fabs(o[i] - w[i]) > 2e-5) {
                std::printf("sampler mismatch case %d token %zu: %g instead of %g\n", it, i, o[i], w[i]);
                return 1;
            }
    }
    std::puts("sampler OK");

    using Clock = std::chrono::steady_clock;
    const std::size_t W = 129280;
    Sampler s(W);
    Rng rng(1);
    std::vector<float> logits(8 * W), one(W);
    for (auto& x : logits) x = g(r);
    Draft d;
    for (std::size_t i = 0; i < 7; ++i) {
        const auto t = r() % W;
        logits[i * W + t] = 60;
        d.tokens.push_back({static_cast<Token>(t), .9f, i < 5 ? Source::Model : Source::Ngram});
        if (i < 5) {
            s.probabilities(std::span(logits).subspan(i * W, W), {}, one);
            d.q.insert(d.q.end(), one.begin(), one.end());
        }
    }
    Draft plain = d;
    plain.q.clear();
    const auto time = [&](const char* name, const Draft& draft, const SamplingParams& p) {
        std::vector<double> t;
        for (int i = 0; i < 40; ++i) {
            const auto a = Clock::now();
            const auto v = verify(s, logits, draft, p, rng);
            t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
            CHECK(v.accepted == 7);
        }
        std::sort(t.begin(), t.end());
        std::printf("verify 7, %s: median %.2f ms, max %.2f\n", name, t[20], t[39]);
    };
    time("default, no q", plain, {});
    time("default, q", d, {});
    time("greedy", plain, {0});
    time("temperature 0.7", plain, {.7f});
    time("temperature 0.7 top_p 0.95", plain, {.7f, .95f});
    time("top_k 40", plain, {1, 1, 0, 40});

    // Broad rows: harder than an accepted draft, where one token holds nearly all the mass.
    for (const float spread : {1.f, 2.5f, 4.f}) {
        std::normal_distribution<float> h(0, spread);
        for (auto& x : one) x = h(r);
        std::vector<float> got(W);
        for (const SamplingParams& p : {SamplingParams{}, SamplingParams{.7f, .95f}, SamplingParams{1, .5f, .001f}, SamplingParams{1, 1, 0, 40}, SamplingParams{.7f, .9f, 0, 1000}}) {
            s.probabilities(one, p, got);
            const auto w = naive(one, p);
            for (std::size_t i = 0; i < W; ++i) CHECK(std::fabs(got[i] - w[i]) <= 2e-6 && (got[i] > 0) == (static_cast<float>(w[i]) > 0));
            std::vector<double> t;
            for (int i = 0; i < 30; ++i) {
                const auto a = Clock::now();
                (void)s.sample(one, p, rng);
                t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - a).count());
            }
            std::sort(t.begin(), t.end());
            std::printf("sample one row, spread %.1f temp %.1f top_p %.2f min_p %.3f top_k %d: median %.2f ms\n", spread, p.temperature, p.top_p, p.min_p, p.top_k, t[15]);
        }
    }

    NgramDrafter n(NgramConfig{});
    std::vector<Token> h(std::size_t{1} << 20);
    for (auto& x : h) x = static_cast<Token>(std::pow(r() / 4294967296.0, 4) * 129000);
    const auto a = Clock::now();
    n.append(h);
    const double append = std::chrono::duration<double, std::micro>(Clock::now() - a).count() / static_cast<double>(h.size());
    std::vector<DraftToken> o;
    std::vector<double> t;
    for (int i = 0; i < 2000; ++i) {
        const auto c = Clock::now();
        o.clear();
        n.draft(std::span(h).subspan(r() % 1000000, 8), 7, o);
        t.push_back(std::chrono::duration<double, std::micro>(Clock::now() - c).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("ngram append %.2f us/token, draft p50 %.1f us p99 %.1f us\n", append, t[1000], t[1980]);
}
