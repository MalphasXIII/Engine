// nemo_words FILE.gguf TEXT... : which part of the tokens of real texts the first N tokens of the vocabulary hold. The tokens
// of a vocabulary built by merges come roughly from the most to the least frequent.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "eng/gguf/model.h"
#include "eng/tok/tokenizer.h"

int main(int argc, char** argv) try {
    const auto model = eng::gguf::Model::open(argv[1], {}, std::nullopt, {.keep_cached = true});
    const eng::tok::Tokenizer words(model.metadata());
    {   // what the vocabulary is made of, by blocks of 32,768
        for (int b = 0; b < 8; ++b) {
            int latin = 0, accent = 0, code = 0, foreign = 0, other = 0;
            for (int t = b * 32768; t < (b + 1) * 32768; ++t) {
                const std::string& w = words.bytes(t);
                bool letters = true, ascii = true, french = false, odd = false;
                for (std::size_t i = 0; i < w.size(); ++i) {
                    const auto c = static_cast<unsigned char>(w[i]);
                    if (c < 0x80) { letters &= (c | 32) >= 'a' && (c | 32) <= 'z' ? true : c == ' ' || c == '\''; continue; }
                    ascii = false;
                    const int d = i + 1 < w.size() ? static_cast<unsigned char>(w[i + 1]) : 0;
                    if (c == 0xc3 && std::string("\xa0\xa2\xa7\xa8\xa9\xaa\xab\xae\xaf\xb4\xb9\xbb\x80\x87\x88\x89\x8a").find(static_cast<char>(d)) != std::string::npos) french = true;
                    else if (c == 0xc5 && (d == 0x93 || d == 0x92)) french = true;
                    else odd = true;
                    ++i;
                }
                if (odd) ++foreign; else if (french) ++accent; else if (ascii && letters) ++latin; else if (ascii) ++code; else ++other;
            }
            std::printf("%6d: ascii letters %5d, french accents %5d, code and digits %5d, foreign %5d\n", b * 32768, latin, accent, code, foreign);
        }
    }
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary);
        const auto t = words.encode(std::string{std::istreambuf_iterator<char>(f), {}}, false);
        std::printf("%-60.60s %7zu tokens |", argv[i], t.size());
        for (int n : {8192, 16384, 32768, 49152, 65536, 98304, 131072}) {
            std::size_t in = 0;
            for (auto v : t) in += v < n;
            std::printf(" %d: %.2f%%", n, 100.0 * static_cast<double>(in) / static_cast<double>(t.size()));
        }
        std::printf("\n   beyond 65536:");
        int shown = 0;
        for (auto v : t) if (v >= 65536 && shown++ < 25) std::printf(" [%s]", std::string(words.bytes(v)).c_str());
        std::printf("\n");
    }
    return 0;
} catch (const std::exception& e) { std::printf("error: %s\n", e.what()); return 1; }
