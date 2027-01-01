#include "eng/tok/chat.h"

#include <cstdint>
#include <stdexcept>

namespace eng::tok {
namespace {

// The bars are U+FF5C and the word separators U+2581.
constexpr std::string_view kBos = "<｜begin▁of▁sentence｜>";
constexpr std::string_view kEos = "<｜end▁of▁sentence｜>";
constexpr std::string_view kSystem = "<｜System｜>";
constexpr std::string_view kUser = "<｜User｜>";
constexpr std::string_view kAssistant = "<｜Assistant｜>";
constexpr std::string_view kThinkStart = "<think>";
constexpr std::string_view kThinkEnd = "</think>";
constexpr std::string_view kImage = "<｜deepseek_image｜>";
// The only control tokens the model may write itself, hence accepted back in assistant text.
constexpr std::string_view kGrounding[] = {"<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
                                           "<｜/box｜>",     "<｜box｜>",     "<｜/ref｜>",   "<｜ref｜>"};

void assistant_text(Prompt& p, std::string_view s) {
    std::size_t start = 0;
    for (std::size_t i = s.find('<'); i != std::string_view::npos; i = s.find('<', i)) {
        std::size_t len = 0;
        for (std::string_view g : kGrounding)
            if (s.substr(i).starts_with(g)) len = g.size();
        if (len == 0) {
            ++i;
            continue;
        }
        p.text(s.substr(start, i - start));
        p.control(s.substr(i, len));
        start = i += len;
    }
    p.text(s.substr(start));
}

// Consecutive user messages form one turn, their texts separated by a blank line.
std::vector<Message> merge_user_messages(std::span<const Message> in) {
    std::vector<Message> out;
    for (const Message& m : in) {
        if (m.content.find(kImage) != std::string::npos || m.reasoning.find(kImage) != std::string::npos)
            throw std::invalid_argument("message text contains the image placeholder token");
        if (m.role == Role::User && !out.empty() && out.back().role == Role::User)
            out.back().content += "\n\n" + m.content;
        else
            out.push_back(m);
    }
    return out;
}

}  // namespace

void Prompt::text(std::string_view t) {
    if (t.empty()) return;
    if (segments_.empty() || segments_.back().control) segments_.push_back({});
    segments_.back().text += t;
}

std::string Prompt::str() const {
    std::string s;
    for (const Segment& g : segments_) s += g.text;
    return s;
}

std::optional<int> effort_from_name(std::string_view name) {
    if (name == "low") return 50;
    if (name == "high") return 75;
    if (name == "max") return 100;
    return std::nullopt;
}

Prompt render_chat(std::span<const Message> messages, const ChatOptions& opt) {
    if (opt.reasoning_effort < 1 || opt.reasoning_effort > 100) throw std::invalid_argument("reasoning effort must be within 1-100");
    const std::vector<Message> msgs = merge_user_messages(messages);

    // A system message after the start opens a turn just like a user message.
    const auto opens_turn = [&](std::size_t i) { return msgs[i].role == Role::User || (msgs[i].role == Role::System && i > 0); };
    std::ptrdiff_t last_turn = -1;
    for (std::size_t i = 0; i < msgs.size(); ++i)
        if (opens_turn(i)) last_turn = static_cast<std::ptrdiff_t>(i);

    Prompt p;
    if (opt.add_bos) p.control(kBos);
    for (std::size_t i = 0; i < msgs.size(); ++i) {
        const Message& m = msgs[i];
        const auto at = static_cast<std::ptrdiff_t>(i);
        if (m.role == Role::System || (i == 0 && opt.thinking)) p.control(kSystem);
        if (i == 0 && opt.thinking)
            p.text("Reasoning Effort: " + std::to_string(opt.reasoning_effort) +
                   " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");

        if (m.role == Role::Assistant) {
            if (opt.thinking && (!opt.drop_thinking || at > last_turn)) {
                assistant_text(p, m.reasoning);
                p.control(kThinkEnd);
            }
            assistant_text(p, m.content);
            p.control(kEos);
            continue;
        }
        if (m.role == Role::User) p.control(kUser);
        p.text(m.content);

        const bool answered_next = i + 1 == msgs.size() || msgs[i + 1].role == Role::Assistant;
        if (opens_turn(i) && answered_next) {
            p.control(kAssistant);
            p.control(opt.thinking && (!opt.drop_thinking || at >= last_turn) ? kThinkStart : kThinkEnd);
        }
    }
    return p;
}

std::vector<TokenId> tokenize(const Tokenizer& tok, const Prompt& prompt) {
    std::vector<TokenId> out;
    for (const Prompt::Segment& s : prompt.segments()) {
        if (s.control) {
            const auto id = tok.special_id(s.text);
            if (!id) throw gguf::Error("the vocabulary has no control token " + s.text);
            out.push_back(*id);
        } else {
            const std::vector<TokenId> ids = tok.encode(s.text, false);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

}  // namespace eng::tok
