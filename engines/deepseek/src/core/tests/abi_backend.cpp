#include "eng/core/backend.h"
#include <algorithm>
#include <array>

namespace eng::core {
namespace {
struct FixtureModel final : Model {
    std::int64_t processed = 0;
    std::size_t vocab() const override { return 4; }
    std::int64_t context_max() const override { return 16; }
    int max_batch() const override { return 8; }
    std::int64_t size() const override { return processed; }
    std::int64_t min_size() const override { return 0; }
    void truncate(std::int64_t size) override { processed = size; }
    void set_mode(Mode mode, float weight) override {
        if (mode != Mode::Approx && weight != 0.f) throw Error(ENG_E_INVALID, "mock mode invalid");
    }
    void forward(std::span<const Token> tokens, int rows, std::span<float> output) override {
        processed += static_cast<std::int64_t>(tokens.size());
        for (int i = 0; i < rows; ++i) {
            auto row = output.subspan(static_cast<std::size_t>(i) * 4, 4);
            std::fill(row.begin(), row.end(), -5.f);
            row[processed - rows + i + 1 >= 3 ? 3 : 1] = 5.f;
        }
    }
};
struct FixtureText final : Text {
    std::array<std::string, 4> names{"", "é", "", ""};
    std::vector<Token> encode_chat(std::span<const ChatMessage> messages, int) const override {
        if (messages.front().content == "too long") return std::vector<Token>(16, 0);
        return {0};
    }
    const std::string& bytes(Token token) const override { return names.at(static_cast<std::size_t>(token)); }
    bool is_control(Token token) const override { return token >= 2; }
    Token end_of_turn() const override { return 3; }
    Token end_of_thinking() const override { return 2; }
};
struct Fixture final : Backend {
    FixtureModel target;
    FixtureText tokenizer;
    Model& model() override { return target; }
    Drafter* drafter() override { return nullptr; }
    const Text& text() const override { return tokenizer; }
    std::string model_id() const override { return "fixture-é"; }
    void fill_metrics(eng_metrics& metrics) const override { metrics.ram_total = 1234; }
};
}
std::unique_ptr<Backend> make_backend(const eng_options& options, const Progress& progress) {
    if (std::string_view(options.model.data, options.model.size) == "missing")
        throw Error(ENG_E_FILE, "mock model missing");
    if (!progress(0, 1) || !progress(1, 1)) throw Error(ENG_E_CANCELLED, "mock load cancelled");
    return std::make_unique<Fixture>();
}
}
