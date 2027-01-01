// The tokens worth proposing in French, in English and in code: the draft then computes half of the vocabulary. The model
// itself keeps all of it when it checks, so this changes the speed only.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "eng/tok/tokenizer.h"

namespace eng::nemo {

// ASCII, the letters of French, its quotes, dashes and symbols; no other alphabet, no accent French does not have.
inline bool western(const std::string& w) {
    for (std::size_t i = 0; i < w.size(); ++i) {
        const auto at = [&](std::size_t k) { return i + k < w.size() ? static_cast<unsigned char>(w[i + k]) : 0u; };
        const unsigned c = at(0);
        if (c < 0x80) continue;
        if (c >= 0x80 && c < 0xc0) { if (i) return false; continue; }   // the end of a character cut in two
        const unsigned d = at(1);
        if (c == 0xc2) { ++i; continue; }                  // degree, quotes, hard space
        if (c == 0xc3) {
            static const std::string french = "\x80\x82\x87\x88\x89\x8a\x8b\x8e\x8f\x94\x97\x99\x9b\xa0\xa2\xa7\xa8\xa9\xaa\xab\xae\xaf\xb4\xb7\xb9\xbb";
            if (d && french.find(static_cast<char>(d)) == std::string::npos) return false;
            ++i;
        } else if (c == 0xc5) { if (d && d != 0x92 && d != 0x93) return false; ++i; }
        else if (c == 0xe2) i += 2;                        // punctuation, arrows, mathematics, boxes
        else if (c == 0xf0) i += 3;                        // small pictures
        else return false;
    }
    return true;
}
inline std::vector<std::int32_t> draft_words(const tok::Tokenizer& words) {
    std::vector<std::int32_t> list;
    for (std::size_t t = 0; t < words.vocab_size(); ++t)
        if (const auto id = static_cast<std::int32_t>(t); words.is_special(id) ? id < 64 : western(words.bytes(id))) list.push_back(id);
    return list;
}

}  // namespace eng::nemo
