// Splits text into the pieces that BPE merges are confined to.
#pragma once
#include <string_view>
#include <vector>

namespace eng::tok {

// Rules of the 'joyai-llm' pre-tokenizer, as published in the model's tokenizer.json. Three splits
// run one after the other, each on the pieces left by the previous one; text a rule does not match
// stays as a piece of its own:
//   1. \p{N}{1,3}
//   2. [U+4E00-U+9FA5 U+3040-U+309F U+30A0-U+30FF]+
//   3. [ASCII punctuation][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]*
//      | \s*[\r\n]+ | \s+(?!\S) | \s+
// The views point into `text` and cover it entirely. Bytes that are not valid UTF-8 are kept and
// treated as characters without a class.
std::vector<std::string_view> pretokenize(std::string_view text);

// Rules of the 'tekken-num3' pre-tokenizer, tried in this order at each position, on the whole text
// (U: letter or mark outside a-z, W: letter or mark outside A-Z):
//   [^\r\n\p{L}\p{N}]?U*W+ | [^\r\n\p{L}\p{N}]?U+W* | groups of three digits counted from the right
//   | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> pretokenize_tekken(std::string_view text);

}  // namespace eng::tok
