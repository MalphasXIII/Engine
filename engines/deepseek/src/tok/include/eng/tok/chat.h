// DeepSeek-V4.1 prompt format for system, user and assistant turns.
// Tool calls, images, latest_reminder and task tokens of the official format are not implemented.
#pragma once
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "eng/tok/tokenizer.h"

namespace eng::tok {

enum class Role { System, User, Assistant };

struct Message {
    Role role = Role::User;
    std::string content;
    std::string reasoning;  // assistant only
};

struct ChatOptions {
    bool thinking = true;
    int reasoning_effort = 75;   // 1 to 100, rendered only when thinking
    bool drop_thinking = true;   // omit reasoning of the turns before the last user message
    bool add_bos = true;
};

// Named efforts of the official format: low 50, high 75, max 100.
std::optional<int> effort_from_name(std::string_view name);

// A prompt keeps template control tokens apart from message text, so that "<think>" or
// "<|User|>"-like spellings inside a message are never encoded as control tokens.
class Prompt {
public:
    struct Segment {
        std::string text;
        bool control = false;
    };
    void control(std::string_view token) { segments_.push_back({std::string(token), true}); }
    void text(std::string_view t);  // adjacent text is joined, as it is tokenized in one run
    const std::vector<Segment>& segments() const { return segments_; }
    std::string str() const;

private:
    std::vector<Segment> segments_;
};

// Renders the conversation; when it ends with a user (or mid-conversation system) message, the
// assistant header that starts the generation is included. Throws std::invalid_argument on an
// effort outside 1-100, and on text holding the image placeholder, as the official encoder does.
Prompt render_chat(std::span<const Message> messages, const ChatOptions& opt = {});

// Throws gguf::Error when the vocabulary lacks a control token of the prompt.
std::vector<TokenId> tokenize(const Tokenizer& tok, const Prompt& prompt);

}  // namespace eng::tok
