#include "eng/spec/spec.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace eng::spec;

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t vocab = 129280;
constexpr std::size_t rows = 8;
constexpr std::size_t samples = 201;

struct Scenario {
    std::string_view label;
    SamplingParams params;
    bool with_q;
};

void run(const Scenario& scenario, std::span<const float> logits) {
    Sampler sampler(vocab);
    Rng rng(2026);
    Draft draft;
    for (Token i = 0; i < 7; ++i) {
        const auto source = scenario.with_q && i < 5 ? Source::Model : Source::Ngram;
        draft.tokens.push_back({i, 1.f, source});
    }
    if (scenario.with_q) {
        draft.q.assign(5 * vocab, 0.f);
        for (std::size_t i = 0; i < 5; ++i) draft.q[i * vocab + i] = 1.f;
    }
    for (int i = 0; i < 16; ++i) static_cast<void>(verify(sampler, logits, draft, scenario.params, rng));

    std::array<double, samples> accepted{};
    std::size_t count = 0;
    for (std::size_t trial = 0; trial < samples; ++trial) {
        const auto start = Clock::now();
        const auto result = verify(sampler, logits, draft, scenario.params, rng);
        const auto end = Clock::now();
        if (result.accepted == 7)
            accepted[count++] = std::chrono::duration<double, std::milli>(end - start).count();
    }
    if (count < samples / 2) throw std::runtime_error("insufficient seven-token acceptance samples");
    auto results = std::span(accepted).first(count);
    std::sort(results.begin(), results.end());
    const double median = (results[(count - 1) / 2] + results[count / 2]) * .5;
    std::cout << scenario.label << " median ms " << median
              << " full-accept samples " << count << '/' << samples << '\n';
}
}  // namespace

int main() try {
    constexpr Scenario cases[] = {
        {"greedy (temperature 0)", {0.f, 1.f, 0.f, 0}, false},
        {"default without q", {}, false},
        {"default with five q rows", {}, true},
        {"temperature 0.7", {.7f, 1.f, 0.f, 0}, false},
        {"temperature 0.7 and top_p 0.95", {.7f, .95f, 0.f, 0}, false},
        {"top_k 40", {1.f, 1.f, 0.f, 40}, false},
    };
    std::vector<float> logits(vocab * rows);
    Rng data(17);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < vocab; ++j)
            logits[i * vocab + j] = -28.f - 8.f * static_cast<float>(data.uniform());
        logits[i * vocab + i] = 1.f;
    }
    std::cout << "synthetic peaked logits, 8 rows of " << vocab << "; timings include only verify\n";
    for (const auto& scenario : cases) run(scenario, logits);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
