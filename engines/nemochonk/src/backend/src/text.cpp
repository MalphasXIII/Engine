#include "text.h"

namespace eng::backend {

namespace {
tok::Tokenizer load(const gguf::Metadata& m) {
    try {
        return tok::Tokenizer(m);
    } catch (const std::exception& e) {
        throw core::Error(ENG_E_FILE, std::string("tokenizer: ") + e.what());
    }
}
}  // namespace

ChatText::ChatText(const gguf::Metadata& metadata) : tok_(load(metadata)) {
    const auto id = tok_.special_id("</think>");
    if (!id) throw core::Error(ENG_E_FILE, "tokenizer: no </think> token");
    end_of_thinking_ = *id;
}

std::vector<core::Token> ChatText::encode_chat(std::span<const core::ChatMessage> messages, int effort) const {
    std::vector<tok::Message> list;
    for (const core::ChatMessage& m : messages) {
        tok::Message t;
        t.role = m.role == ENG_ROLE_SYSTEM ? tok::Role::System : m.role == ENG_ROLE_ASSISTANT ? tok::Role::Assistant : tok::Role::User;
        t.content = m.content;
        t.reasoning = m.reasoning;
        list.push_back(std::move(t));
    }
    tok::ChatOptions o;
    o.thinking = effort > 0;
    if (effort > 0) o.reasoning_effort = effort;
    // DeepSeek starts a text with a control token. With the 1.5-bit weights, that token makes the model lose
    // about 1 word in 100 near the start: the word gets the huge activations of the start token and the
    // sentence breaks ("Anthrop9"). llama.cpp does the same. Measured by gmodel_lost on 8 exchanges:
    // 5 tokens lost of 510 with it, 0 without, perplexity 3.00 and 2.90.
    o.add_bos = false;
    try {
        return tok::tokenize(tok_, tok::render_chat(list, o));
    } catch (const std::invalid_argument& e) {
        throw core::Error(ENG_E_INVALID, e.what());
    }
}

}  // namespace eng::backend
