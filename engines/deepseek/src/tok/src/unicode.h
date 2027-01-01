// Character classes used by the pre-tokenizer.
#pragma once
#include <cstdint>

namespace eng::tok {

enum class CharClass : std::uint8_t { Other, Letter, Mark, Number, Punct, Symbol };  // \p{L} \p{M} \p{N} \p{P} \p{S}

CharClass char_class(std::uint32_t cp) noexcept;
bool is_space(std::uint32_t cp) noexcept;  // White_Space property, regex \s

}  // namespace eng::tok
