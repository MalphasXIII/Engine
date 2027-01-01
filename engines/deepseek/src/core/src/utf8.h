#pragma once
#include <cstddef>
#include <string_view>

namespace eng::core::utf8 {
struct Character { std::size_t count; bool valid; bool incomplete; };
inline Character inspect(std::string_view text) {
    const auto first = static_cast<unsigned char>(text.front());
    if (first < 0x80) return {1, true, false};
    std::size_t length = 0;
    if (first >= 0xc2 && first <= 0xdf) length = 2;
    else if (first >= 0xe0 && first <= 0xef) length = 3;
    else if (first >= 0xf0 && first <= 0xf4) length = 4;
    else return {1, false, false};
    for (std::size_t i = 1; i < length; ++i) {
        if (i == text.size()) return {i, false, true};
        const auto digit = static_cast<unsigned char>(text[i]);
        if (digit < 0x80 || digit > 0xbf) return {i, false, false};
        if (i == 1 && ((first == 0xe0 && digit < 0xa0) || (first == 0xed && digit > 0x9f) ||
                       (first == 0xf0 && digit < 0x90) || (first == 0xf4 && digit > 0x8f)))
            return {1, false, false};
    }
    return {length, true, false};
}
inline bool valid(std::string_view text) {
    while (!text.empty()) {
        const auto part = inspect(text);
        if (!part.valid) return false;
        text.remove_prefix(part.count);
    }
    return true;
}
inline std::size_t prefix(std::string_view text, std::size_t max_bytes) {
    std::size_t offset = 0;
    while (offset < text.size() && offset < max_bytes) {
        const auto part = inspect(text.substr(offset));
        if (!part.valid || part.count > max_bytes - offset) break;
        offset += part.count;
    }
    return offset;
}
}
