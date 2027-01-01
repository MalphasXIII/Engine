#include "eng/tok/tokenizer.h"

#include <algorithm>
#include <array>
#include <queue>
#include <stdexcept>

#include "eng/tok/utf8.h"
#include "pretokenize.h"

namespace eng::tok {
namespace {

using gguf::Error;

constexpr std::int64_t kNormalToken = 1;  // tokenizer.ggml.token_type; anything else is an added token

std::uint64_t pair_key(TokenId a, TokenId b) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
}

// The GPT-2 byte alphabet: printable Latin-1 bytes stand for themselves, the other 68 are written
// as U+0100, U+0101, ... in increasing byte order.
struct ByteAlphabet {
    std::array<std::int16_t, 0x144> byte_of;
    ByteAlphabet() {
        byte_of.fill(-1);
        std::size_t next = 0x100;
        for (int b = 0; b < 256; ++b) {
            const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
            byte_of[printable ? static_cast<std::size_t>(b) : next++] = static_cast<std::int16_t>(b);
        }
    }
    std::string decode(std::string_view token) const {
        std::string out;
        while (!token.empty()) {
            const Decoded d = decode_utf8(token);
            if (d.status != Decoded::Ok || d.cp >= byte_of.size() || byte_of[d.cp] < 0)
                throw Error("tokenizer.ggml.tokens: a normal token is not in the byte-level alphabet");
            out += static_cast<char>(byte_of[d.cp]);
            token.remove_prefix(d.len);
        }
        return out;
    }
};

}  // namespace

Tokenizer::Tokenizer(const gguf::Metadata& md) {
    const std::string& model = md.at("tokenizer.ggml.model").as_string();
    const std::string& pre = md.at("tokenizer.ggml.pre").as_string();
    tekken_ = pre == "tekken-num3";
    if (model != "gpt2" || (pre != "joyai-llm" && !tekken_)) throw Error("unsupported tokenizer: model '" + model + "', pre '" + pre + "'");

    const std::vector<std::string>& tokens = md.at("tokenizer.ggml.tokens").as_string_array();
    const std::vector<std::int64_t> types = md.at("tokenizer.ggml.token_type").as_int_array();
    if (types.size() != tokens.size()) throw Error("tokenizer.ggml.token_type and tokenizer.ggml.tokens differ in length");
    if (tokens.size() > INT32_MAX) throw Error("tokenizer.ggml.tokens is too large");

    const ByteAlphabet alphabet;
    std::fill(std::begin(byte_id_), std::end(byte_id_), -1);
    trie_id_.push_back(-1);
    std::unordered_map<std::string_view, TokenId> normal_ids;  // by spelling in the file
    normal_ids.reserve(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto id = static_cast<TokenId>(i);
        const bool special = types[i] != kNormalToken;
        if (tokens[i].empty()) throw Error("tokenizer.ggml.tokens: token " + std::to_string(i) + " is empty");
        special_.push_back(special);
        bytes_.push_back(special ? tokens[i] : alphabet.decode(tokens[i]));
        const bool added = special ? special_ids_.emplace(tokens[i], id).second : normal_ids.emplace(tokens[i], id).second;
        if (tekken_ && !special) whole_.emplace(bytes_.back(), id);
        if (!added) throw Error("tokenizer.ggml.tokens: token " + std::to_string(i) + " is a duplicate");
        if (special) {
            std::uint32_t node = 0;
            for (char c : tokens[i]) {
                const std::uint64_t key = (std::uint64_t{node} << 8) | static_cast<std::uint8_t>(c);
                const auto [it, is_new] = trie_.emplace(key, static_cast<std::uint32_t>(trie_id_.size()));
                if (is_new) trie_id_.push_back(-1);
                node = it->second;
            }
            trie_id_[node] = id;
        } else if (bytes_.back().size() == 1) {
            byte_id_[static_cast<std::uint8_t>(bytes_.back()[0])] = id;
        }
    }
    for (int b = 0; b < 256; ++b)
        if (byte_id_[b] < 0) throw Error("tokenizer.ggml.tokens: no token for byte " + std::to_string(b));

    const std::vector<std::string>& merges = md.at("tokenizer.ggml.merges").as_string_array();
    if (merges.size() > UINT32_MAX) throw Error("tokenizer.ggml.merges is too large");
    merges_.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string_view m = merges[rank];
        const std::size_t space = m.find(' ');
        const auto id_of = [&](std::string_view s) {
            const auto it = normal_ids.find(s);
            if (it == normal_ids.end()) throw Error("tokenizer.ggml.merges: merge " + std::to_string(rank) + " uses an unknown token");
            return it->second;
        };
        if (space == std::string_view::npos) throw Error("tokenizer.ggml.merges: merge " + std::to_string(rank) + " has no separator");
        const std::string_view left = m.substr(0, space), right = m.substr(space + 1);
        const Merge entry{static_cast<std::uint32_t>(rank), id_of(std::string(left) + std::string(right))};
        merges_.emplace(pair_key(id_of(left), id_of(right)), entry);  // the first occurrence has priority
    }

    const auto token_id = [&](const char* key) {
        const std::uint64_t id = md.at(key).as_uint();
        if (id >= bytes_.size()) throw Error(std::string(key) + " is out of range");
        return static_cast<TokenId>(id);
    };
    bos_ = token_id("tokenizer.ggml.bos_token_id");
    eos_ = token_id("tokenizer.ggml.eos_token_id");
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<TokenId>& out) const {
    struct Symbol {
        TokenId id;
        std::int64_t prev, next;  // -1 at the ends
    };
    struct Candidate {
        std::uint32_t rank;
        std::int64_t left, right;
        TokenId left_id, right_id, merged;
        // Lowest rank first, then leftmost.
        bool operator<(const Candidate& o) const { return rank != o.rank ? rank > o.rank : left > o.left; }
    };
    std::vector<Symbol> sym(piece.size());
    const auto n = static_cast<std::int64_t>(piece.size());
    for (std::int64_t i = 0; i < n; ++i)
        sym[i] = {byte_id_[static_cast<std::uint8_t>(piece[i])], i - 1, i + 1 < n ? i + 1 : -1};

    std::priority_queue<Candidate> queue;
    const auto consider = [&](std::int64_t l, std::int64_t r) {
        if (l < 0 || r < 0) return;
        const auto it = merges_.find(pair_key(sym[l].id, sym[r].id));
        if (it != merges_.end()) queue.push({it->second.rank, l, r, sym[l].id, sym[r].id, it->second.id});
    };
    for (std::int64_t i = 0; i + 1 < n; ++i) consider(i, i + 1);
    while (!queue.empty()) {
        const Candidate c = queue.top();
        queue.pop();
        // Stale when either side was merged since; an absorbed symbol has id -1.
        if (sym[c.left].id != c.left_id || sym[c.right].id != c.right_id || sym[c.left].next != c.right) continue;
        sym[c.left].id = c.merged;
        sym[c.left].next = sym[c.right].next;
        sym[c.right].id = -1;
        if (sym[c.left].next >= 0) sym[sym[c.left].next].prev = c.left;
        consider(sym[c.left].prev, c.left);
        consider(c.left, sym[c.left].next);
    }
    for (std::int64_t i = 0; i >= 0; i = sym[i].next) out.push_back(sym[i].id);
}

void Tokenizer::encode_plain(std::string_view text, std::vector<TokenId>& out) const {
    if (!tekken_) {
        for (std::string_view piece : pretokenize(text)) encode_piece(piece, out);
        return;
    }
    for (std::string_view piece : pretokenize_tekken(text)) {
        const auto it = whole_.find(std::string(piece));
        if (it != whole_.end()) out.push_back(it->second);
        else encode_piece(piece, out);
    }
}

std::pair<TokenId, std::size_t> Tokenizer::match_special(std::string_view text) const {
    std::pair<TokenId, std::size_t> best{-1, 0};
    std::uint32_t node = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const auto it = trie_.find((std::uint64_t{node} << 8) | static_cast<std::uint8_t>(text[i]));
        if (it == trie_.end()) break;
        node = it->second;
        if (trie_id_[node] >= 0) best = {trie_id_[node], i + 1};
    }
    return best;
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<TokenId> out;
    if (parse_special) {
        std::size_t start = 0;
        for (std::size_t i = 0; i < text.size();) {
            const auto [id, len] = match_special(text.substr(i));
            if (len == 0) {
                ++i;
                continue;
            }
            encode_plain(text.substr(start, i - start), out);
            out.push_back(id);
            start = i += len;
        }
        text.remove_prefix(start);
    }
    encode_plain(text, out);
    return out;
}

const std::string& Tokenizer::bytes(TokenId id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= bytes_.size()) throw std::out_of_range("token id " + std::to_string(id) + " is out of range");
    return bytes_[static_cast<std::size_t>(id)];
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_control) const {
    std::string out;
    for (TokenId id : ids) {
        const std::string& b = bytes(id);
        if (!skip_control || !is_special(id)) out += b;
    }
    return out;
}

std::optional<TokenId> Tokenizer::special_id(std::string_view text) const {
    const auto it = special_ids_.find(std::string(text));
    return it == special_ids_.end() ? std::nullopt : std::optional(it->second);
}

bool Tokenizer::is_special(TokenId id) const { return id >= 0 && static_cast<std::size_t>(id) < special_.size() && special_[static_cast<std::size_t>(id)]; }

}  // namespace eng::tok
