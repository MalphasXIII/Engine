// Byte-level BPE tokenizer built from GGUF metadata.
#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "eng/gguf/header.h"

namespace eng::tok {

using TokenId = std::int32_t;

class Tokenizer {
public:
    // Supports tokenizer.ggml.model 'gpt2' with tokenizer.ggml.pre 'joyai-llm' or 'tekken-num3'. Throws
    // gguf::Error when the metadata is missing, inconsistent or of another kind.
    explicit Tokenizer(const gguf::Metadata& md);

    // parse_special: added tokens spelled in `text` become their id (the longest match wins).
    // Otherwise they are ordinary text, which is what untrusted input needs.
    // BOS is never added here.
    std::vector<TokenId> encode(std::string_view text, bool parse_special) const;

    // Bytes of one token; may be a part of a UTF-8 sequence. Throws std::out_of_range on a bad id.
    const std::string& bytes(TokenId id) const;
    // Concatenated bytes. For text to display piece by piece, feed bytes() to a Utf8Stream.
    // skip_control drops every added token, <think> and </think> included.
    std::string decode(std::span<const TokenId> ids, bool skip_control = false) const;

    std::optional<TokenId> special_id(std::string_view text) const;  // added tokens only
    bool is_special(TokenId id) const;                               // same set
    std::size_t vocab_size() const { return bytes_.size(); }
    TokenId bos() const { return bos_; }
    TokenId eos() const { return eos_; }

private:
    struct Merge {
        std::uint32_t rank;
        TokenId id;
    };
    void encode_plain(std::string_view text, std::vector<TokenId>& out) const;
    void encode_piece(std::string_view piece, std::vector<TokenId>& out) const;
    // Longest added token at the start of `text`; length 0 when there is none.
    std::pair<TokenId, std::size_t> match_special(std::string_view text) const;

    bool tekken_ = false;                                   // other splitting rules; a piece that is a token stays whole
    std::unordered_map<std::string, TokenId> whole_;        // normal tokens by bytes, tekken only
    std::vector<std::string> bytes_;                        // by id
    std::vector<bool> special_;                             // by id
    TokenId byte_id_[256];                                  // token of each single byte
    std::unordered_map<std::uint64_t, Merge> merges_;       // key: left id << 32 | right id
    std::unordered_map<std::string, TokenId> special_ids_;
    std::unordered_map<std::uint64_t, std::uint32_t> trie_;  // node << 8 | byte -> node
    std::vector<TokenId> trie_id_;                           // by node, -1 when no token ends there
    TokenId bos_ = -1, eos_ = -1;
};

}  // namespace eng::tok
