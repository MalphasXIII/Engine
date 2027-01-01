// core::Text over the tokenizer of the model file.
#pragma once
#include "eng/core/backend.h"
#include "eng/tok/chat.h"

namespace eng::backend {

class ChatText final : public core::Text {
public:
    explicit ChatText(const gguf::Metadata& metadata);   // throws core::Error(ENG_E_FILE)
    std::vector<core::Token> encode_chat(std::span<const core::ChatMessage> messages, int effort) const override;
    const std::string& bytes(core::Token id) const override { return tok_.bytes(id); }
    bool is_control(core::Token id) const override { return tok_.is_special(id); }
    core::Token end_of_turn() const override { return tok_.eos(); }
    core::Token end_of_thinking() const override { return end_of_thinking_; }

    const tok::Tokenizer& tokenizer() const { return tok_; }

private:
    tok::Tokenizer tok_;
    core::Token end_of_thinking_ = -1;
};

}  // namespace eng::backend
