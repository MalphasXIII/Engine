#include "unicode.h"

#include <algorithm>
#include <iterator>

#include "eng/tok/utf8.h"

namespace eng::tok {
namespace {
struct Range {
    std::uint32_t first, last;
    CharClass cls;
};
constexpr Range kRanges[] = {
#include "unicode_table.inc"
};
constexpr std::string_view kReplacement = "\xEF\xBF\xBD";
}  // namespace

CharClass char_class(std::uint32_t cp) noexcept {
    const Range* r = std::upper_bound(std::begin(kRanges), std::end(kRanges), cp, [](std::uint32_t c, const Range& x) { return c < x.first; });
    if (r == std::begin(kRanges)) return CharClass::Other;
    --r;
    return cp <= r->last ? r->cls : CharClass::Other;
}

bool is_space(std::uint32_t c) noexcept {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

Decoded decode_utf8(std::string_view s) noexcept {
    const auto byte = [&](std::size_t i) { return static_cast<std::uint8_t>(s[i]); };
    const std::uint32_t b0 = byte(0);
    if (b0 < 0x80) return {b0, 1, Decoded::Ok};
    if (b0 < 0xC2 || b0 > 0xF4) return {0, 1, Decoded::Invalid};
    const std::uint32_t need = b0 < 0xE0 ? 1 : b0 < 0xF0 ? 2 : 3;
    std::uint32_t cp = b0 & (0x3Fu >> need);
    for (std::uint32_t i = 1; i <= need; ++i) {
        if (i == s.size()) return {0, i, Decoded::Incomplete};
        const std::uint32_t b = byte(i);
        std::uint32_t lo = 0x80, hi = 0xBF;
        if (i == 1) {  // second-byte limits exclude overlong forms, surrogates and > U+10FFFF
            if (b0 == 0xE0) lo = 0xA0;
            if (b0 == 0xED) hi = 0x9F;
            if (b0 == 0xF0) lo = 0x90;
            if (b0 == 0xF4) hi = 0x8F;
        }
        if (b < lo || b > hi) return {0, i, Decoded::Invalid};
        cp = (cp << 6) | (b & 0x3F);
    }
    return {cp, need + 1, Decoded::Ok};
}

void append_utf8(std::string& out, std::uint32_t c) {
    const auto put = [&](std::uint32_t b) { out += static_cast<char>(b); };
    if (c < 0x80) {
        put(c);
    } else if (c < 0x800) {
        put(0xC0 | (c >> 6));
        put(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        put(0xE0 | (c >> 12));
        put(0x80 | ((c >> 6) & 0x3F));
        put(0x80 | (c & 0x3F));
    } else {
        put(0xF0 | (c >> 18));
        put(0x80 | ((c >> 12) & 0x3F));
        put(0x80 | ((c >> 6) & 0x3F));
        put(0x80 | (c & 0x3F));
    }
}

std::string Utf8Stream::push(std::string_view bytes) {
    held_ += bytes;
    std::string out;
    std::string_view rest = held_;
    while (!rest.empty()) {
        const Decoded d = decode_utf8(rest);
        if (d.status == Decoded::Incomplete) break;
        out += d.status == Decoded::Ok ? rest.substr(0, d.len) : kReplacement;
        rest.remove_prefix(d.len);
    }
    held_ = std::string(rest);
    return out;
}

std::string Utf8Stream::finish() {
    std::string out(held_.empty() ? std::string_view{} : kReplacement);
    held_.clear();
    return out;
}

}  // namespace eng::tok
