#include "pretokenize.h"

#include <cstddef>
#include <cstdint>

#include "eng/tok/utf8.h"
#include "unicode.h"

namespace eng::tok {
namespace {

struct Char {
    std::size_t pos;  // byte position in the text
    std::uint32_t cp;
    CharClass cls;
    bool space;

    bool newline() const { return cp == '\r' || cp == '\n'; }
    bool word() const { return cls == CharClass::Letter || cls == CharClass::Mark; }
    bool punct() const { return cls == CharClass::Punct || cls == CharClass::Symbol; }
    bool ascii_alpha() const { return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'); }
    bool ascii_punct() const { return cp < 0x80 && punct(); }
    bool cjk() const { return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF); }
    bool number() const { return cls == CharClass::Number; }
};

class Splitter {
public:
    explicit Splitter(std::string_view text) : text_(text) {
        chars_.reserve(text.size());
        for (std::size_t i = 0; i < text.size();) {
            const Decoded d = decode_utf8(text.substr(i));
            if (d.status == Decoded::Ok) {
                chars_.push_back({i, d.cp, char_class(d.cp), is_space(d.cp)});
                i += d.len;
            } else {
                chars_.push_back({i, 0xFFFFFFFF, CharClass::Other, false});
                ++i;
            }
        }
    }

    std::vector<std::string_view> run() {
        // Rules 1 and 2 are single-character runs that no other rule can see across, so one scan
        // finds the same boundaries as the two successive splits.
        const std::size_t n = chars_.size();
        for (std::size_t i = 0; i < n;) {
            std::size_t j = i;
            if (chars_[i].number()) {
                while (j < n && j < i + 3 && chars_[j].number()) ++j;
                emit(i, j);
            } else if (chars_[i].cjk()) {
                while (j < n && chars_[j].cjk()) ++j;
                split_words(i, j);
            } else {
                while (j < n && !chars_[j].number() && !chars_[j].cjk()) ++j;
                split_words(i, j);
            }
            i = j;
        }
        return std::move(out_);
    }

    std::vector<std::string_view> run_tekken() {
        for (std::size_t i = 0; i < chars_.size();) {
            const std::size_t j = match_tekken(i);
            emit(i, j);
            i = j;
        }
        return std::move(out_);
    }

private:
    static bool upper(const Char& c) { return c.word() && !(c.cp >= 'a' && c.cp <= 'z'); }
    static bool lower(const Char& c) { return c.word() && !(c.cp >= 'A' && c.cp <= 'Z'); }
    static bool plain(const Char& c) { return !c.space && c.cls != CharClass::Letter && !c.number(); }

    std::size_t match_tekken(std::size_t i) const {
        const std::size_t n = chars_.size();
        const Char& c = chars_[i];
        const bool prefix = !c.newline() && c.cls != CharClass::Letter && !c.number();
        // U*W+, giving back what U* took too much. The optional character first, then without it.
        for (int skip_one = prefix ? 1 : 0; skip_one >= 0; --skip_one) {
            const std::size_t from = i + static_cast<std::size_t>(skip_one);
            for (std::size_t j = skip(from, n, upper) + 1; j-- > from;)
                if (j < n && lower(chars_[j])) return skip(j, n, lower);
        }
        for (int skip_one = prefix ? 1 : 0; skip_one >= 0; --skip_one) {
            const std::size_t from = i + static_cast<std::size_t>(skip_one), j = skip(from, n, upper);
            if (j > from) return skip(j, n, lower);
        }
        if (c.number()) {
            const std::size_t run = skip(i, n, [](const Char& x) { return x.number(); }) - i;
            return i + (run % 3 ? run % 3 : 3);
        }
        if (plain(c) || (c.cp == ' ' && i + 1 < n && plain(chars_[i + 1])))
            return skip(skip(i + 1, n, plain), n, [](const Char& x) { return x.newline() || x.cp == '/'; });
        const std::size_t run = skip(i, n, [](const Char& x) { return x.space; });
        for (std::size_t j = run; j > i; --j)
            if (chars_[j - 1].newline()) return j;
        return run == n || run - i == 1 ? run : run - 1;
    }

    void emit(std::size_t begin, std::size_t end) {
        if (begin == end) return;
        const std::size_t a = chars_[begin].pos;
        const std::size_t b = end < chars_.size() ? chars_[end].pos : text_.size();
        out_.push_back(text_.substr(a, b - a));
    }

    // First index in [i, end) that does not satisfy the predicate.
    template <class Pred>
    std::size_t skip(std::size_t i, std::size_t end, Pred p) const {
        while (i < end && p(chars_[i])) ++i;
        return i;
    }

    // End of the match of rule 3 at i, or i when nothing matches. `end` is the end of the piece.
    std::size_t match(std::size_t i, std::size_t end) const {
        const Char& c = chars_[i];
        const bool has_next = i + 1 < end;
        const auto word = [](const Char& x) { return x.word(); };
        const auto punct = [](const Char& x) { return x.punct(); };
        const auto newline = [](const Char& x) { return x.newline(); };

        if (c.ascii_punct() && has_next && chars_[i + 1].ascii_alpha())
            return skip(i + 1, end, [](const Char& x) { return x.ascii_alpha(); });
        if (c.word()) return skip(i, end, word);
        if (!c.newline() && !c.punct() && has_next && chars_[i + 1].word()) return skip(i + 1, end, word);
        if (c.punct() || (c.cp == ' ' && has_next && chars_[i + 1].punct()))
            return skip(skip(i + 1, end, punct), end, newline);
        if (!c.space) return i;

        const std::size_t run = skip(i, end, [](const Char& x) { return x.space; });
        for (std::size_t j = run; j > i; --j)
            if (chars_[j - 1].newline()) return j;  // \s*[\r\n]+ reaches the last line break of the run
        // \s+(?!\S) leaves the last space to the word that follows; a single space falls to \s+.
        return run == end || run - i == 1 ? run : run - 1;
    }

    void split_words(std::size_t begin, std::size_t end) {
        std::size_t unmatched = begin;
        for (std::size_t i = begin; i < end;) {
            const std::size_t j = match(i, end);
            if (j == i) {
                ++i;
                continue;
            }
            emit(unmatched, i);
            emit(i, j);
            unmatched = i = j;
        }
        emit(unmatched, end);
    }

    std::string_view text_;
    std::vector<Char> chars_;
    std::vector<std::string_view> out_;
};

}  // namespace

std::vector<std::string_view> pretokenize(std::string_view text) { return Splitter(text).run(); }

std::vector<std::string_view> pretokenize_tekken(std::string_view text) { return Splitter(text).run_tekken(); }

}  // namespace eng::tok
