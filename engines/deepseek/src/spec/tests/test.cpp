#include "eng/spec/spec.h"
#include <array>
#include <algorithm>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
using namespace eng::spec;

namespace {
bool measure = false;
std::size_t allocations = 0;
void check(bool expected) {
    if (!expected) throw std::runtime_error("spec test assertion failed");
}
}
void* operator new(std::size_t size) {
    if (measure) ++allocations;
    if (auto* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace eng::spec::test_detail {
bool weights(int variant, std::span<const float> input, std::span<float> out);
bool probabilities(int variant, std::span<const float> input, const SamplingParams& params,
                   std::span<float> out);
}

namespace {
std::vector<double> reference(std::span<const float> row, const SamplingParams& p) {
    std::vector<std::size_t> order(row.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto key = [&](std::size_t i) {
        return std::isnan(row[i]) ? -std::numeric_limits<float>::infinity() : row[i];
    };
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return key(a) == key(b) ? a < b : key(a) > key(b);
    });
    const auto maximum = key(order.front());
    std::vector<double> result(row.size());
    if (p.temperature == 0) {
        result[order.front()] = 1.;
        return result;
    }
    const auto limit = p.top_k ? static_cast<std::size_t>(p.top_k) : row.size();
    double total = 0.;
    for (const auto i : std::span(order).first(limit)) {
        const double delta = (static_cast<double>(key(i)) - maximum) / p.temperature;
        if (key(i) == maximum) result[i] = 1.;
        else if (delta >= -87.) result[i] = std::exp(delta);
        total += result[i];
    }
    const double threshold = total * p.top_p;
    double cumulative = 0., kept = 0.;
    for (const auto i : std::span(order).first(limit)) {
        const auto w = result[i];
        if ((p.top_p != 1 && cumulative >= threshold) || w < p.min_p) result[i] = 0.;
        cumulative += w;
        kept += result[i];
    }
    for (auto& w : result) w /= kept;
    return result;
}

void compare_probabilities(std::span<const float> row, const SamplingParams& p) {
    const auto expected = reference(row, p);
    std::vector<float> output(row.size());
    Sampler sampler(row.size());
    sampler.probabilities(row, p, output);
    for (std::size_t i = 0; i < row.size(); ++i) {
        check((output[i] > 0) == (expected[i] > 0));
        check(std::abs(static_cast<double>(output[i]) - expected[i]) <= 2e-5);
    }
    const auto automatic = output;
    for (int kernel = 0; kernel < 3; ++kernel) {
        if (!test_detail::probabilities(kernel, row, p, output)) continue;
        for (std::size_t i = 0; i < row.size(); ++i) {
            check((output[i] > 0) == (expected[i] > 0));
            check(std::abs(static_cast<double>(output[i]) - expected[i]) <= 2e-5);
            check(std::abs(static_cast<double>(output[i]) - automatic[i]) <= 1e-6);
        }
    }
}

void reference_suite() {
    Rng rng(101);
    for (unsigned trial = 0; trial < 3000; ++trial) {
        const auto size = static_cast<std::size_t>(1 + rng.next() % 300);
        std::vector<float> row(size);
        for (auto& x : row) {
            const auto code = static_cast<int>(rng.next() % 83);
            if (code == 0) x = std::numeric_limits<float>::quiet_NaN();
            else if (code == 1) x = -std::numeric_limits<float>::infinity();
            else x = static_cast<float>(code - 42) * .087f;
        }
        row[rng.next() % size] = 0;
        SamplingParams p;
        p.temperature = trial % 19 == 0 ? 0.f : .2f + static_cast<float>(rng.next() % 195) * .01f;
        p.top_p = trial % 5 == 0 ? 1.f : .05f + static_cast<float>(rng.next() % 94) * .01f;
        p.min_p = trial % 3 == 0 ? 0.f : static_cast<float>(rng.next() % 95) * .01f;
        p.top_k = trial % 4 == 0 ? 0 : static_cast<std::int32_t>(1 + rng.next() % size);
        compare_probabilities(row, p);
    }

    constexpr std::size_t width = 129280;
    std::vector<float> row(width);
    for (int shape = 0; shape < 3; ++shape) {
        for (std::size_t i = 0; i < width; ++i) {
            if (shape == 0) row[i] = i == 7 ? 8.f : -8.f - static_cast<float>(i % 31) / 7.f;
            else if (shape == 1) {
                double sum = 0.;
                for (int sample = 0; sample < 12; ++sample) sum += rng.uniform();
                row[i] = static_cast<float>(sum - 6.);
            } else row[i] = 1.f + static_cast<float>(i % 97) * .00000012f;
        }
        row[19] = std::numeric_limits<float>::quiet_NaN();
        row[20] = -std::numeric_limits<float>::infinity();
        for (const SamplingParams p : {SamplingParams{}, {.7f, .95f, 0.f, 0},
                                        {.7f, .95f, .04f, 40}, {.6f, .8f, .05f, 4096}})
            compare_probabilities(row, p);
    }

    std::fill(row.begin(), row.end(), 1.f);
    compare_probabilities(row, {1.f, .5f, 0.f, 0});
    compare_probabilities(row, {1.f, .5f, 0.f, 40});
    std::vector<float> out(width);
    Sampler sampler(width);
    measure = true;
    sampler.probabilities(row, {.7f, .95f, 0.f, 0}, out);
    sampler.probabilities(row, {.7f, .95f, .2f, 40}, out);
    static_cast<void>(sampler.sample(row, {.7f, .95f, 0.f, 0}, rng));
    measure = false;
}

void exp_suite() {
    constexpr std::size_t count = 1000003;
    std::vector<float> input(count), baseline(count), output(count);
    for (std::size_t i = 0; i < count; ++i)
        input[i] = static_cast<float>(-87. * static_cast<double>(i) / static_cast<double>(count - 1));
    input[count - 2] = std::nextafter(-87.f, -std::numeric_limits<float>::infinity());
    input[count - 3] = -100.f;
    input[count - 4] = -std::numeric_limits<float>::infinity();
    check(test_detail::weights(0, input, baseline));
    for (int kernel = 0; kernel < 3; ++kernel) {
        if (!test_detail::weights(kernel, input, output)) continue;
        for (std::size_t i = 0; i < count; ++i) {
            if (input[i] < -87.f) check(output[i] == 0);
            else {
                const auto ref = std::exp(static_cast<double>(input[i]));
                check(std::abs(static_cast<double>(output[i]) - ref) <= 1e-6 * ref);
                check(std::abs(static_cast<double>(output[i]) - baseline[i]) <= 1e-6 * ref);
            }
        }
    }
}

void lazy_draft_validation() {
    Sampler sampler(2);
    Rng rng(76);
    const auto original = rng;
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    std::array<float, 6> logits{5, -50, 5, -50, 5, -50};
    Draft draft{{{1, 1, Source::Model}, {0, 1, Source::Model}}, {0, 1, nan, 0}};
    const SamplingParams p{.7f, 1, 0, 1};
    const auto early = verify(sampler, logits, draft, p, rng);
    check(early.accepted == 0 && early.next == 0);
    draft.tokens[0].id = 0;
    draft.q[0] = 1;
    draft.q[1] = 0;
    bool caught = false;
    try { static_cast<void>(verify(sampler, logits, draft, p, rng)); }
    catch (const std::invalid_argument&) { caught = true; }
    check(caught);

    Rng untouched = original;
    logits[4] = nan;
    logits[5] = nan;
    caught = false;
    try { static_cast<void>(verify(sampler, logits, draft, p, untouched)); }
    catch (const std::invalid_argument&) { caught = true; }
    auto control = original;
    check(caught && untouched.next() == control.next());

    logits[4] = 5;
    logits[5] = -50;
    draft.q = {.9995f, 0, 1, 0};
    check(verify(sampler, logits, draft, p, rng).accepted == 2);
    draft.q[0] = .998f;
    caught = false;
    try { static_cast<void>(verify(sampler, logits, draft, p, rng)); }
    catch (const std::invalid_argument&) { caught = true; }
    check(caught);

    std::array<float, 2> alias{1.f, 1.f};
    sampler.probabilities(alias, {}, alias);
    check(alias[0] == .5f && alias[1] == .5f);
}
}  // namespace

int main() try {
    reference_suite();
    exp_suite();
    lazy_draft_validation();
    constexpr std::size_t width = 8;
    Rng oracle(42);
    // Reference vector generated by an independent integer implementation of
    // https://prng.di.unimi.it/xoshiro256plusplus.c and splitmix64.c.
    for (auto value : {0xd0764d4f4476689fULL, 0x519e4174576f3791ULL,
                       0xfbe07cfb0c24ed8cULL, 0xb37d9f600cd835b8ULL})
        check(oracle.next() == value);
    Rng rng(42);
    Sampler sampler(width);
    std::array<float, width> out{}, row{1, 1, 0, -1, -2, -3, -4, std::numeric_limits<float>::quiet_NaN()};
    sampler.probabilities(row, {0, 1, 0, 0}, out);
    check(out[0] == 1 && out[1] == 0);
    sampler.probabilities(row, {1, 1, 0, 2}, out);
    check(out[0] == .5f && out[1] == .5f && out[2] == 0);
    sampler.probabilities(row, {1, .49f, 0, 2}, out);
    check(out[0] == 1 && out[1] == 0);
    row[1] = 1e30f;
    row[0] = -1e30f;
    check(sampler.sample(row, {}, rng) == 1);

    NgramDrafter ngram({2, 4, 30});
    const std::array<Token, 9> text{1, 2, 3, 4, 1, 2, 5, 1, 2};
    ngram.append(text);
    std::vector<DraftToken> generated;
    ngram.draft({}, 1, generated);
    check(generated.size() == 1 && generated[0].id == 5 && generated[0].confidence == .5f);
    ngram.truncate(6);
    generated.clear();
    ngram.draft({}, 1, generated);
    check(generated.size() == 1 && generated[0].id == 3);

    Controller controller({});
    check(controller.next_window() == 5);
    controller.report({5, 0, 1, 1});
    check(controller.next_window() == 0);
    controller.report({0, 0, 0, 1});
    check(controller.next_window() == 0);
    for (int w = 4; w <= 7; ++w) controller.report({w, w, .1, w == 6 ? 1. : 3.});
    check(controller.next_window() == 6);

    std::vector<float> logits(8 * width);
    Draft proposal;
    proposal.tokens.reserve(7);
    for (int pass = 0; pass < 10000; ++pass) {
        proposal.tokens.clear();
        const int n = pass % 8;
        std::array<Token, 8> winners{};
        for (int i = 0; i <= n; ++i) {
            const auto greedy = static_cast<Token>(rng.next() % width);
            winners[i] = greedy;
            for (std::size_t j = 0; j < width; ++j) logits[i * width + j] = j == static_cast<std::size_t>(greedy) ? 5.f : 0.f;
            if (i < n) proposal.tokens.push_back({pass % 3 ? greedy : static_cast<Token>(rng.next() % width), 1, Source::Ngram});
        }
        int expected = 0;
        while (expected < n && proposal.tokens[expected].id == winners[expected]) ++expected;
        const auto actual = verify(sampler, std::span(logits).first((n + 1) * width), proposal, {0, 1, 0, 0}, rng);
        check(actual.accepted == expected && actual.next == winners[expected]);
    }

    for (unsigned variant = 0; variant < 4; ++variant) {
        constexpr unsigned runs = 1000000;
        std::array<unsigned, width * width> plain{}, speculative{};
        std::array<std::array<float, width>, width> transition{};
        for (unsigned a = 0; a < width; ++a)
            for (unsigned b = 0; b < width; ++b) transition[a][b] = .14f * static_cast<float>((a + 3 * b) % width);
        const SamplingParams params{1, variant == 3 ? .8f : 1.f, 0, 0};
        std::array<float, 3 * width> inputs{};
        Draft draft;
        draft.tokens.resize(2);
        if (variant != 1) draft.q.assign((variant == 2 ? 1 : 2) * width, 1.f / width);
        measure = true;
        for (unsigned pass = 0; pass < runs; ++pass) {
            const auto start = static_cast<Token>(rng.next() % width);
            const auto a = sampler.sample(transition[start], params, rng);
            const auto b = sampler.sample(transition[a], params, rng);
            ++plain[a * width + b];
            const bool random_first = variant != 1;
            const bool random_second = variant == 0 || variant == 3;
            const auto x = random_first ? static_cast<Token>(rng.next() % width) : start;
            const auto y = random_second ? static_cast<Token>(rng.next() % width) : x;
            draft.tokens[0] = {x, .5f, random_first ? Source::Model : Source::Ngram};
            draft.tokens[1] = {y, .5f, random_second ? Source::Model : Source::Ngram};
            std::copy(transition[start].begin(), transition[start].end(), inputs.begin());
            std::copy(transition[x].begin(), transition[x].end(), inputs.begin() + width);
            std::copy(transition[y].begin(), transition[y].end(), inputs.begin() + 2 * width);
            const auto verdict = verify(sampler, inputs, draft, params, rng);
            const Token first = verdict.accepted ? x : verdict.next;
            const Token second = verdict.accepted == 2 ? y :
                verdict.accepted == 1 ? verdict.next : sampler.sample(transition[first], params, rng);
            ++speculative[first * width + second];
        }
        measure = false;
        double chi_square = 0;
        unsigned active = 0;
        for (unsigned i = 0; i < plain.size(); ++i) {
            const unsigned total = plain[i] + speculative[i];
            if (!total) continue;
            const double difference = static_cast<double>(plain[i]) - speculative[i];
            chi_square += difference * difference / total;
            ++active;
        }
        // Compute the chi-square survival probability by numerically integrating its density.
        const double half = (active - 1) / 2.0;
        const double step = .025;
        double survival = 0;
        for (double t = chi_square / 2 + step / 2; t < chi_square / 2 + 300; t += step)
            survival += std::exp((half - 1) * std::log(t) - t - std::lgamma(half)) * step;
        check(survival >= .001);
    }
    check(allocations == 0);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
