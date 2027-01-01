// UTF-8 decoding for tokenizer input and streamed output.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace eng::tok {

struct Decoded {
    std::uint32_t cp = 0;   // valid only when status == Ok
    std::uint32_t len = 0;  // bytes consumed: the sequence, or the ill-formed part to replace
    enum Status { Ok, Invalid, Incomplete } status = Invalid;
};

// Decodes the sequence at the start of `s` (not empty). Rejects overlong forms, surrogates and
// values above U+10FFFF. Incomplete: `s` ends inside a sequence that is well-formed so far.
Decoded decode_utf8(std::string_view s) noexcept;

void append_utf8(std::string& out, std::uint32_t cp);

// Turns a stream of token bytes into valid UTF-8: a sequence cut between two tokens is held back
// until it is complete, and ill-formed bytes become U+FFFD.
class Utf8Stream {
public:
    std::string push(std::string_view bytes);
    std::string finish();  // end of stream: a pending partial sequence becomes U+FFFD
    bool pending() const { return !held_.empty(); }

private:
    std::string held_;
};

}  // namespace eng::tok
