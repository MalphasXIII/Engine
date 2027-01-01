// Tests with the real vocabulary. usage: tok_real_test <tests/data> <directory with s1.gguf>
#include <algorithm>
#include <bit>
#include <chrono>
#include <random>

#include "check.h"
#include "eng/tok/chat.h"
#include "eng/tok/utf8.h"

using namespace eng::tok;
namespace fs = std::filesystem;

namespace {

fs::path g_data, g_model;
using Ids = std::vector<TokenId>;

// FIPS 180-4. The round constants are the fractional parts of cube roots of the first primes.
std::string sha256_hex(std::string m) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const std::uint64_t bits = m.size() * 8;
    m += '\x80';
    while (m.size() % 64 != 56) m += '\0';
    for (int i = 7; i >= 0; --i) m += static_cast<char>(bits >> (8 * i));
    for (std::size_t at = 0; at < m.size(); at += 64) {
        std::uint32_t w[64], v[8];
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = 0;
            for (std::size_t j = 0; j < 4; ++j) w[i] = (w[i] << 8) | static_cast<std::uint8_t>(m[at + 4 * i + j]);
        }
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + w[i - 7] + (std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   (std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t t1 = v[7] + (std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^ std::rotr(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const std::uint32_t t2 = (std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^ std::rotr(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    std::string out;
    char buf[9];
    for (std::uint32_t x : h) {
        std::snprintf(buf, sizeof buf, "%08x", x);
        out += buf;
    }
    return out;
}

std::string python_list(const Ids& ids) {
    std::string s = "[";
    for (TokenId id : ids) s += (s.size() > 1 ? ", " : "") + std::to_string(id);
    return s + "]";
}

std::size_t count(const Ids& ids, TokenId id) { return static_cast<std::size_t>(std::count(ids.begin(), ids.end(), id)); }

// Independent: SHA-256 of the ids given by the Hugging Face tokenizers for the check string, as
// recorded in llama.cpp's conversion/base.py for the 'joyai-llm' pre-tokenizer.
void published_hash(const Tokenizer& t) {
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string hash = sha256_hex(python_list(t.encode(read_file(g_data / "chktxt.txt"), true)));
    std::printf("check string hash: %s\n", hash.c_str());
    CHECK(hash == "b4b8ca1f9769494fbd956ebc4c249de6131fb277a4a3345a7a92c7dd7a55808d");
}

// Our own second implementation (tools/gen_ref_cases.py), not an official source.
void reference_cases(const Tokenizer& t) {
    std::ifstream f(g_data / "ref_cases.txt");
    std::string line;
    int cases = 0, wrong = 0;
    while (std::getline(f, line)) {
        if (line.starts_with('#')) continue;
        const std::size_t tab = line.find('\t');
        std::string text, ids;
        for (std::size_t i = 0; i + 1 < tab; i += 2) text += static_cast<char>(std::stoi(line.substr(i, 2), nullptr, 16));
        const Ids got = t.encode(text, false);
        for (TokenId id : got) ids += (ids.empty() ? "" : ",") + std::to_string(id);
        ++cases;
        if (ids != line.substr(tab + 1)) {
            if (++wrong <= 5) std::printf("mismatch for %s\n  got      %s\n  expected %s\n", line.substr(0, tab).c_str(), ids.c_str(), line.substr(tab + 1).c_str());
        }
        CHECK(t.decode(got) == text);
    }
    std::printf("reference cases: %d, mismatches: %d\n", cases, wrong);
    CHECK(cases == 482 && wrong == 0);
}

// Expected ids and counts taken from the official encoding/test_encoding.py.
void official_ids(const Tokenizer& t) {
    CHECK(t.bos() == 0 && t.eos() == 1);
    const auto ids_of = [&](const std::vector<Message>& m) {
        const Prompt p = render_chat(m, {.thinking = false});
        const Ids ids = tokenize(t, p);
        CHECK(t.decode(ids) == p.str());
        return ids;
    };
    // test_literal_user_tokens_keep_template_boundaries
    const Ids a = ids_of({{Role::User, "Explain <think>, ｜DSML｜ and <｜ref｜>.", ""}});
    CHECK(a.front() == 0 && a.size() > 2 && a[a.size() - 2] == 128804 && a.back() == 128822);
    CHECK(count(a, 128821) == 0 && count(a, 128825) == 0 && count(a, 129278) == 0);
    // test_previous_prompt_can_be_inspected_as_literal_input, with a user turn in place of the tool turn
    const std::string previous = render_chat(std::vector<Message>{{Role::User, "hello", ""}}, {.thinking = false}).str();
    const Ids b = ids_of({{Role::User, previous, ""}, {Role::Assistant, "acknowledged", ""}, {Role::User, previous, ""}});
    CHECK(count(b, 0) == 1 && count(b, 128803) == 2 && count(b, 128804) == 2);
    // test_grounding_tokens_are_preserved_only_in_assistant_content, without the tool call
    const Ids c = ids_of({{Role::User, "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜", ""}, {Role::Assistant, "<｜box｜>1,2<｜/box｜>", ""}});
    CHECK(count(c, 129275) == 1 && count(c, 129276) == 1 && count(c, 129277) == 0 && count(c, 129278) == 0 && count(c, 128821) == 0);
}

void round_trips(const Tokenizer& t) {
    // For a prompt without look-alike text, both ways of recognising control tokens agree.
    const std::string golden = read_file(g_data / "official_output_2.txt");
    const Ids ids = t.encode(golden, true);
    CHECK(t.decode(ids) == golden && count(ids, 0) == 1 && count(ids, 1) == 2 && count(ids, 128803) == 2);

    std::string streamed;
    Utf8Stream s;
    const std::string text = "Streaming 😶‍🌫️ 𠀀𠀁 កាន់តែ 漢字 é";
    bool split_sequence = false;
    for (TokenId id : t.encode(text, false)) {
        streamed += s.push(t.bytes(id));
        split_sequence |= s.pending();
    }
    CHECK(split_sequence && streamed + s.finish() == text);

    std::mt19937 rng(3);
    bool ok = true;
    for (int i = 0; i < 2000; ++i) {
        std::string bytes(rng() % 200, '\0');
        for (char& ch : bytes) ch = static_cast<char>(rng());
        ok &= t.decode(t.encode(bytes, true)) == bytes;
    }
    CHECK(ok);
    for (std::size_t id = 0; id < t.vocab_size(); ++id)
        if (t.is_special(static_cast<TokenId>(id))) ok &= t.encode(t.bytes(static_cast<TokenId>(id)), true) == Ids{static_cast<TokenId>(id)};
    CHECK(ok);
}

void speed(const Tokenizer& t) {
    std::string text;
    while (text.size() < 4'000'000) text += read_file(g_data / "chktxt.txt");
    for (const std::string& s : {text, std::string(1'000'000, 'a')}) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t n = t.encode(s, true).size();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("encode: %zu bytes, %zu tokens, %.3f s\n", s.size(), n, sec);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || !argv[2][0]) {
        std::printf("skipped: ENG_TEST_DATA is empty\n");
        return 77;
    }
    g_data = argv[1];
    g_model = argv[2];
    return run_tests([] {
        const Tokenizer t(eng::gguf::read_header(g_model / "s1.gguf").metadata);
        published_hash(t);
        reference_cases(t);
        official_ids(t);
        round_trips(t);
        speed(t);
    });
}
