#include "eng/core/generator.h"
#include <algorithm>
#include <array>
#include <iostream>

using namespace eng::core;
namespace {
constexpr Token turn = 19;
constexpr Token thought = 18;
Token prediction(std::span<const Token> sequence) {
    std::uint64_t state = 0xcbf29ce484222325ULL;
    for (const auto token : sequence) state = (state ^ static_cast<std::uint64_t>(token)) * 1099511628211ULL;
    return sequence.size() % 11 == 0 ? turn : static_cast<Token>((state >> 29) % 18);
}
struct MockModel final : Model {
    std::vector<Token> tokens;
    unsigned resets = 0;
    bool fail = false;
    std::size_t vocab() const override { return 20; }
    std::int64_t context_max() const override { return 256; }
    int max_batch() const override { return 16; }
    std::int64_t size() const override { return static_cast<std::int64_t>(tokens.size()); }
    std::int64_t min_size() const override { return std::max<std::int64_t>(0, size() - 12); }
    void truncate(std::int64_t n) override {
        if (n < 0 || n > size() || (n && n < min_size())) throw Error(ENG_E_INTERNAL, "invalid mock rollback");
        if (!n) ++resets;
        tokens.resize(static_cast<std::size_t>(n));
    }
    void set_mode(Mode, float) override {}
    void forward(std::span<const Token> input, int rows, std::span<float> out) override {
        if (fail) { fail = false; throw Error(ENG_E_GPU, "mock GPU failure"); }
        if (input.empty() || input.size() > 16 || rows < 0 || static_cast<std::size_t>(rows) > input.size() ||
            out.size() != static_cast<std::size_t>(rows) * vocab() || tokens.size() + input.size() > 256)
            throw Error(ENG_E_INTERNAL, "invalid mock forward");
        const auto first = input.size() - static_cast<std::size_t>(rows);
        for (std::size_t i = 0; i < input.size(); ++i) {
            tokens.push_back(input[i]);
            if (i < first) continue;
            auto p = out.subspan((i - first) * vocab(), vocab());
            std::fill(p.begin(), p.end(), -30.f);
            p[static_cast<std::size_t>(prediction(tokens))] = 15.f;
        }
    }
};
struct MockText final : Text {
    std::array<std::string, 20> table = {"a", "b", "c", "\xf0", "\x9f", "\x8c", "\x9e", "\xff",
        "é", "x", "y", "z", "1", "2", "3", "4", "5", "6", "", ""};
    std::vector<Token> encode_chat(std::span<const ChatMessage> messages, int) const override {
        std::vector<Token> result{0};
        for (const auto& message : messages)
            for (const unsigned char ch : message.content) result.push_back(static_cast<Token>(ch % 17));
        return result;
    }
    const std::string& bytes(Token token) const override { return table.at(static_cast<std::size_t>(token)); }
    bool is_control(Token token) const override { return token >= thought; }
    Token end_of_turn() const override { return turn; }
    Token end_of_thinking() const override { return thought; }
};
struct MockDraft final : Drafter {
    MockModel& model;
    unsigned variant = 0;
    explicit MockDraft(MockModel& source) : model(source) {}
    int max_tokens() const override { return 5; }
    void propose(Token last, int max, const eng::spec::SamplingParams&, eng::spec::Rng&, eng::spec::Draft& out) override {
        auto sequence = model.tokens;
        sequence.push_back(last);
        for (int i = 0; i < max; ++i) {
            if (variant == 2 || (variant == 3 && i > 2)) break;
            auto token = prediction(sequence);
            if (variant == 1) token = (token + 1) % 20;
            sequence.push_back(token);
            out.tokens.push_back({token, 1.f, eng::spec::Source::Model});
        }
    }
};
struct MockBackend final : Backend {
    MockModel m;
    MockText t;
    MockDraft d{m};
    Model& model() override { return m; }
    Drafter* drafter() override { return &d; }
    const Text& text() const override { return t; }
    std::string model_id() const override { return "mock-generator"; }
    void fill_metrics(eng_metrics& out) const override { out.ram_total = 123; }
};
void check(bool valid) { if (!valid) throw std::runtime_error("core test assertion failed"); }
}
int main() try {
    MockBackend exact, speculative;
    std::int64_t tick = 0;
    const Clock clock = [&] { tick += 1000; return tick; };
    Generator plain(exact, {Mode::Exact, 0.f, false}, clock);
    Generator accelerated(speculative, {Mode::Exact, 0.f, true}, clock);
    Request request;
    request.temperature = 0;
    request.seed = 123;
    request.effort = 0;
    for (unsigned i = 0; i < 2000; ++i) {
        request.messages = {{ENG_ROLE_USER, "prompt " + std::to_string(i), ""}};
        request.max_tokens = i % 23 + 1;
        speculative.d.variant = i % 4;
        std::string a, b;
        Finish x, y;
        plain.generate(request, [&](auto, auto text) { a.append(text); return true; }, x);
        accelerated.generate(request, [&](auto, auto text) { b.append(text); return true; }, y);
        check(a == b && x.reason == y.reason && x.completion_tokens == y.completion_tokens);
        check(x.completion_tokens <= request.max_tokens);
    }
    eng_metrics metrics{};
    accelerated.metrics(metrics);
    check(metrics.state == ENG_STATE_IDLE && metrics.context_max == 256 && metrics.ram_total == 123);
    request.messages[0].content.assign(255, 'a');
    Finish finish;
    try {
        accelerated.generate(request, [](auto, auto) { return true; }, finish);
        return 2;
    } catch (const Error& e) { check(e.code() == ENG_E_CONTEXT && finish.prompt_tokens == 256); }
    request.messages[0].content = "a";
    speculative.m.fail = true;
    try {
        accelerated.generate(request, [](auto, auto) { return true; }, finish);
        return 3;
    } catch (const Error& e) { check(e.code() == ENG_E_GPU); }
    accelerated.generate(request, [](auto, auto) { return true; }, finish);
    plain.cancel();
    plain.generate(request, [](auto, auto) { return true; }, finish);
    check(finish.reason != ENG_FINISH_CANCELLED);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
