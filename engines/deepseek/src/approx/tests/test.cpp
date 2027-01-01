#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>

#include "eng/approx/chooser.h"
#include "eng/model/ops.h"

using namespace eng;
using approx::Chooser;
using approx::Config;
using cache::Tier;
using gops::RouteEntry;
constexpr auto kTop = gops::kRouteTop;

static int failures = 0;
#define CHECK(c) \
    do { if (!(c)) { if (++failures < 20) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static std::mt19937 rng(9);

static std::vector<RouteEntry> rank(const std::vector<float>& logits, const std::vector<float>& bias) {
    std::vector<RouteEntry> e(logits.size());
    for (std::size_t i = 0; i < e.size(); ++i) {
        const double x = logits[i];
        e[i].expert = static_cast<std::uint32_t>(i);
        e[i].score = static_cast<float>(std::sqrt(std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x)))));
        e[i].biased = e[i].score + bias[i];
    }
    std::sort(e.begin(), e.end(), [](auto& a, auto& b) { return a.biased != b.biased ? a.biased > b.biased : a.expert < b.expert; });
    e.resize(kTop);
    return e;
}
static bool equal(const std::vector<cache::Selection>& a, const std::vector<cache::Selection>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](auto& x, auto& y) { return x.expert == y.expert && x.position == y.position && x.weight == y.weight; });
}
// Expert i of the row is number i + base, score 2 - i / 10, no bias.
static std::vector<RouteEntry> ladder(std::uint32_t base = 0) {
    std::vector<RouteEntry> r;
    for (std::uint32_t i = 0; i < kTop; ++i) r.push_back({base + i, 2.0f - 0.1f * i, 2.0f - 0.1f * i});
    return r;
}
static std::vector<int> experts(const std::vector<cache::Selection>& s, int position = 0) {
    std::vector<int> e;
    for (const auto& x : s) if (x.position == position) e.push_back(x.expert);
    return e;
}
using List = std::vector<int>;

int main() {
    std::normal_distribution<float> g;
    std::vector<cache::Selection> out, other;
    std::vector<Tier> tiers(384, Tier::Disk);
    Chooser exact{Config{}};
    for (int row = 0; row < 100000; ++row) {                 // the model's own choice, bit for bit
        const std::size_t n = row % 10 ? 48 : 384;
        std::vector<float> logits(n), bias(n);
        for (std::size_t i = 0; i < n; ++i) {
            logits[i] = row % 3 ? g(rng) : std::round(g(rng));   // ties
            bias[i] = row % 3 ? g(rng) * .1f : 0;
        }
        exact.choose(row % 2 != 0, rank(logits, bias), 1, tiers, out);
        const auto ref = model::route(logits, bias.data(), 6, 1.5f);
        CHECK(out.size() == 6);
        for (int i = 0; i < 6; ++i) CHECK(out[i].expert == ref.experts[i] && out[i].weight == ref.weights[i]);
    }
    {
        Config c;
        c.active = 1;
        Chooser one(c);
        one.choose(false, ladder(), 1, tiers, out);
        CHECK(out.size() == 1 && out[0].weight == 3.0f);
    }
    // Rules, by hand.
    Config c;
    c.max_score_gap = 0.55f;
    {
        std::fill(tiers.begin(), tiers.end(), Tier::Ram);
        Chooser a(c);
        tiers[5] = tiers[6] = Tier::Disk, tiers[7] = Tier::Ram, tiers[8] = Tier::Vram;
        a.choose(true, ladder(), 1, tiers, out);
        CHECK((experts(out) == List{0, 1, 2, 3, 4, 7}));      // the next present one, VRAM or not
        const double sum = 1e-20 + 2.0f + 1.9f + 1.8f + 1.7f + 1.6f + 1.3f;
        CHECK(std::abs(out[5].weight - 1.3 / sum * 1.5) < 1e-6);
        CHECK(a.stats().replaced == 1 && std::abs(a.stats().replaced_weight - 1.5 / 10.5) < 1e-6);
        a.choose(false, ladder(), 1, tiers, out);
        CHECK((experts(out) == List{0, 1, 2, 3, 4, 5}));
        tiers[1] = Tier::Disk;                               // 5 takes 7 first; 1 is then too far from 8
        a.choose(true, ladder(), 1, tiers, out);
        CHECK((experts(out) == List{0, 1, 2, 3, 4, 7}));
        tiers[1] = Tier::Ram, tiers[4] = tiers[3] = Tier::Disk;  // three absent, two allowed, the smallest first
        a.choose(true, ladder(), 1, tiers, out);
        CHECK((experts(out) == List{0, 1, 2, 3, 7, 8}));
        std::fill(tiers.begin(), tiers.end(), Tier::Disk);
        a.choose(true, ladder(), 1, tiers, out);
        CHECK((experts(out) == List{0, 1, 2, 3, 4, 5}));      // nobody to replace them
    }
    {   // expert 5 cannot be replaced for the second position: it is loaded, so the first keeps it too
        std::fill(tiers.begin(), tiers.end(), Tier::Ram);
        tiers[5] = Tier::Disk;
        auto two = ladder();
        auto second = ladder(100);
        second[0] = {5, 3.0f, 3.0f};
        two.insert(two.end(), second.begin(), second.end());
        Chooser a(c);
        a.choose(true, two, 2, tiers, out);
        CHECK((experts(out, 0) == List{0, 1, 2, 3, 4, 5}) && (experts(out, 1) == List{5, 101, 102, 103, 104, 105}));
        CHECK(a.stats().replaced == 0);
    }
    // Random properties, order of the positions, gap 0.
    for (int round = 0; round < 20000; ++round) {
        Config k;
        k.max_score_gap = static_cast<float>(rng() % 100) / 100.0f, k.max_replaced = static_cast<std::uint8_t>(rng() % 5);
        const std::uint32_t npos = 1 + rng() % 8;
        tiers.assign(64, Tier::Ram);
        for (auto& t : tiers) t = static_cast<Tier>(rng() % 3);
        std::vector<std::vector<RouteEntry>> rows;
        std::vector<RouteEntry> flat, reversed;
        for (std::uint32_t p = 0; p < npos; ++p) {
            std::vector<float> logits(64), bias(64);
            for (auto& v : logits) v = round % 2 ? g(rng) : std::round(g(rng) * 2) / 2;
            rows.push_back(rank(logits, bias));
        }
        for (auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
        for (auto r = rows.rbegin(); r != rows.rend(); ++r) reversed.insert(reversed.end(), r->begin(), r->end());
        Chooser a(k);
        a.choose(true, flat, npos, tiers, out);
        CHECK(out.size() == npos * 6u);
        std::set<int> loaded;
        for (const auto& s : out) if (tiers[s.expert] == Tier::Disk) loaded.insert(s.expert);
        for (std::uint32_t p = 0; p < npos; ++p) {
            const auto e = experts(out, static_cast<int>(p));
            const std::set<int> set(e.begin(), e.end());
            CHECK(e.size() == 6 && set.size() == 6);
            int swapped = 0;
            float worst_gap = 0;
            std::vector<float> gone, came;
            for (std::uint32_t i = 0; i < kTop; ++i) {
                const auto& r = rows[p][i];
                const bool in = set.count(static_cast<int>(r.expert)) != 0;
                if (i < 6 && !in) {
                    ++swapped, gone.push_back(r.biased);
                    CHECK(tiers[r.expert] == Tier::Disk && !loaded.count(static_cast<int>(r.expert)));
                }
                if (i >= 6 && in) {
                    came.push_back(r.biased);
                    CHECK(tiers[r.expert] != Tier::Disk);
                }
            }
            CHECK(swapped <= k.max_replaced && gone.size() == came.size());
            for (const float x : gone) worst_gap = std::max(worst_gap, x - *std::max_element(came.begin(), came.end()));
            CHECK(worst_gap <= k.max_score_gap);
        }
        a.choose(true, reversed, npos, tiers, other);
        for (std::uint32_t p = 0; p < npos; ++p) CHECK(experts(out, static_cast<int>(p)) == experts(other, static_cast<int>(npos - 1 - p)));
        k.max_score_gap = 0;
        a.set_config(k);
        a.choose(true, flat, npos, tiers, out);
        exact.choose(false, flat, npos, tiers, other);
        CHECK(equal(out, other));
    }
    {   // settle
        Config k;
        k.renormalise = true;
        Chooser a(k);
        const std::vector<cache::Selection> s{{1, 0, .5f}, {2, 0, .25f}, {3, 0, .25f}, {1, 1, .6f}, {4, 1, .4f}, {5, 2, 1.0f}};
        const std::vector<mem::Skipped> skip{{2, 1}, {5, 4}, {1, 0}};
        float f[8];
        a.settle(s, skip, f);
        CHECK(std::abs(f[0] - 1.0f / .75f) < 1e-6f && f[1] == 1 && f[2] == 1 && f[7] == 1);
        CHECK(a.stats().skipped == 2 && std::abs(a.stats().skipped_weight - 1.25) < 1e-6);
        k.renormalise = false;
        a.set_config(k);
        a.settle(s, skip, f);
        CHECK(f[0] == 1);
    }
    for (Config bad : {Config{0}, Config{17}, Config{6, -1.0f}, Config{6, 1.5f, -1.0f}}) {
        bool threw = false;
        try { Chooser x(bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }
    std::vector<RouteEntry> four;
    for (int p = 0; p < 4; ++p) { const auto l = ladder(p * 7); four.insert(four.end(), l.begin(), l.end()); }
    tiers.assign(384, Tier::Ram);
    for (int i = 0; i < 40; i += 3) tiers[i] = Tier::Disk;
    Chooser a(c);
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 10000; ++i) a.choose(true, four, 4, tiers, out);
    std::printf("4 positions: %.2f us\n", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 10000);
    std::printf(failures ? "%d failures\n" : "all passed\n", failures);
    return failures != 0;
}
