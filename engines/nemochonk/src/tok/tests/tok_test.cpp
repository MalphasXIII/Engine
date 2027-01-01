// Tokenizer and chat format tests that need no model file. usage: tok_test <tests/data>
#include "check.h"
#include "eng/tok/chat.h"
#include "eng/tok/utf8.h"
#include "gguf_builder.h"
#include "pretokenize.h"
#include "unicode.h"

using namespace eng::tok;
using eng::gguf::Error;
using eng::gguf::ValueType;

namespace {

std::filesystem::path g_data;

std::string join(const std::vector<std::string_view>& v) {
    std::string s;
    for (auto x : v) s += (s.empty() ? "" : "|") + std::string(x);
    return s;
}

void utf8() {
    CHECK(decode_utf8("A").cp == 'A');
    CHECK(decode_utf8("é").cp == 0xE9 && decode_utf8("漢").cp == 0x6F22 && decode_utf8("🚀").cp == 0x1F680);
    for (const char* bad : {"\x80", "\xC0\x80", "\xE0\x80\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xFF", "\xC3("})
        CHECK(decode_utf8(bad).status == Decoded::Invalid);
    CHECK(decode_utf8("\xF0\x9F\x9A").status == Decoded::Incomplete);
    for (std::uint32_t cp = 0; cp < 0x110000; ++cp) {
        if (cp >= 0xD800 && cp < 0xE000) continue;
        std::string s;
        append_utf8(s, cp);
        const Decoded d = decode_utf8(s);
        if (d.status != Decoded::Ok || d.cp != cp || d.len != s.size()) CHECK(!"UTF-8 round-trip");
    }

    Utf8Stream s;
    std::string out;
    const std::string text = "a漢🚀é";
    for (char c : text) out += s.push(std::string_view(&c, 1));
    CHECK(out == text && !s.pending() && s.finish().empty());
    CHECK(s.push("\xF0\x9F").empty() && s.pending());
    CHECK(s.push("x") == "\xEF\xBF\xBDx");
    CHECK(s.push("\xE6").empty() && s.finish() == "\xEF\xBF\xBD" && !s.pending());
}

void classes() {
    CHECK(char_class('a') == CharClass::Letter && char_class('5') == CharClass::Number && char_class('_') == CharClass::Punct);
    CHECK(char_class('$') == CharClass::Symbol && char_class(' ') == CharClass::Other && char_class(0) == CharClass::Other);
    CHECK(char_class(0x301) == CharClass::Mark && char_class(0x6F22) == CharClass::Letter && char_class(0x663) == CharClass::Number);
    CHECK(char_class(0xFF5C) == CharClass::Symbol && char_class(0x3002) == CharClass::Punct && char_class(0x10FFFF) == CharClass::Other);
}

void splitting() {
    CHECK(join(pretokenize("Hello  world 12345!")) == "Hello| | world| |123|45|!");
    CHECK(join(pretokenize("don't.\n\nx  ")) == "don|'t|.\n\n|x|  ");
    CHECK(join(pretokenize("日本語テキストabc")) == "日本語テキスト|abc");
    CHECK(join(pretokenize("  \n  a")) == "  \n| | a");
    CHECK(join(pretokenize("a\xFF\xC3 b")) == "a|\xFF\xC3| b");
    CHECK(pretokenize("").empty());
}

// Bytes as tokens 0-255, then merges and two added tokens.
eng::gguf::Metadata small_vocab(std::string_view pre = "joyai-llm", std::string_view bad_merge = "") {
    std::vector<std::string> tokens;
    std::uint32_t next = 0x100;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        append_utf8(tokens.emplace_back(), printable ? b : next++);
    }
    for (const char* t : {"ab", "abc", "bc", "aa", "<think>", "<think>>"}) tokens.push_back(t);
    std::vector<std::int32_t> types(tokens.size(), 1);
    types[260] = 3;
    types[261] = 4;
    std::vector<std::string> merges{"b c", "a b", "ab c", "a a"};
    if (!bad_merge.empty()) merges.emplace_back(bad_merge);
    GgufBuilder b;
    b.str("tokenizer.ggml.model", "gpt2").str("tokenizer.ggml.pre", pre).strings("tokenizer.ggml.tokens", tokens);
    b.array("tokenizer.ggml.token_type", ValueType::I32, types).strings("tokenizer.ggml.merges", merges);
    b.u32("tokenizer.ggml.bos_token_id", 0).u32("tokenizer.ggml.eos_token_id", 1);
    return parse_bytes(b.build()).metadata;
}

void bpe() {
    const Tokenizer t(small_vocab());
    using Ids = std::vector<TokenId>;
    CHECK((t.encode("abc", false) == Ids{'a', 258}));  // "b c" outranks "a b"
    CHECK((t.encode("ab", false) == Ids{256}));
    CHECK((t.encode("aaaaa", false) == Ids{259, 259, 'a'}));  // leftmost first
    CHECK((t.encode("ab<think>ab", true) == Ids{256, 260, 256}));
    CHECK((t.encode("<think>>", true) == Ids{261}));  // longest added token
    CHECK(t.encode("<think>", false).size() == 7);
    CHECK(t.encode("", true).empty());
    std::string all;
    for (int b = 0; b < 256; ++b) all += static_cast<char>(b);
    CHECK(t.decode(t.encode(all, false)) == all);  // arbitrary bytes survive
    CHECK(t.decode(Ids{'x', 260, 'y'}) == "x<think>y" && t.decode(Ids{'x', 260, 'y'}, true) == "xy");
    CHECK_THROWS(t.bytes(-1), std::out_of_range, "out of range");
    CHECK_THROWS(t.bytes(262), std::out_of_range, "out of range");
    CHECK_THROWS(Tokenizer(small_vocab("qwen2")), Error, "unsupported tokenizer");
    CHECK_THROWS(Tokenizer(small_vocab("joyai-llm", "a zz")), Error, "unknown token");
    CHECK_THROWS(Tokenizer(small_vocab("joyai-llm", "ab")), Error, "no separator");
}

const std::string kSys = "<｜System｜>", kUsr = "<｜User｜>", kAst = "<｜Assistant｜>", kBosEos = "<｜end▁of▁sentence｜>";

std::string effort_line(int n) {
    return "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: " + std::to_string(n) +
           " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
}

std::string render(std::vector<Message> m, bool thinking, int effort = 75, bool drop = true) {
    return render_chat(m, {.thinking = thinking, .reasoning_effort = effort, .drop_thinking = drop}).str();
}

// Expected strings copied from the official encoding/test_encoding.py and encoding/tests.
void chat_official() {
    // Messages of official_input_2.json, golden prompt in official_output_2.txt.
    CHECK(render({{Role::System, "You are a helpful assistant.", ""},
                  {Role::User, "Hello", ""},
                  {Role::Assistant, "Hi there! How can I help you?", "The user said hello, I should greet back."},
                  {Role::User, "What is the capital of France?", ""},
                  {Role::Assistant, "The capital of France is Paris.", "The user asks about the capital of France. It is Paris."}},
                 false) == read_file(g_data / "official_output_2.txt"));
    // test_v41_maps_reasoning_effort_to_1_100_budget
    for (int n : {1, 42, 50, 75, 100})
        CHECK(render({{Role::User, "question", ""}}, true, n) == effort_line(n) + "<｜User｜>question<｜Assistant｜><think>");
    CHECK(effort_from_name("low") == 50 && effort_from_name("high") == 75 && effort_from_name("max") == 100);
    CHECK(!effort_from_name("medium") && !effort_from_name("xhigh"));
    for (int n : {-1, 0, 101}) CHECK_THROWS(render({{Role::User, "question", ""}}, true, n), std::invalid_argument, "1-100");
    // test_v41_chat_mode_has_no_reasoning_effort_or_system_token
    CHECK(render({{Role::User, "hello", ""}}, false, 100) == "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>");
    // test_v41_leading_system_message_uses_system_token
    CHECK(render({{Role::System, "You are a helpful assistant.", ""}, {Role::User, "hello", ""}}, false) ==
          "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>hello<｜Assistant｜></think>");
    // test_v41_mid_conversation_system_message
    CHECK(render({{Role::System, "sys", ""}, {Role::User, "q1", ""}, {Role::Assistant, "a1", "r1"}, {Role::System, "mid sys", ""}}, true, 88) ==
          effort_line(88) + "sys<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜System｜>mid sys<｜Assistant｜><think>");
    // test_v41_rejects_image_placeholder_in_text
    CHECK_THROWS(render({{Role::User, "hi <｜deepseek_image｜>", ""}}, false), std::invalid_argument, "image placeholder");
}

// Expected strings worked out by us from reading encoding.py; no official golden covers them.
void chat_derived() {
    const std::vector<Message> two{{Role::User, "q1", ""}, {Role::Assistant, "a1", "r1"}, {Role::User, "q2", ""}, {Role::Assistant, "a2", "r2"}};
    CHECK(render(two, true) == effort_line(75) + kUsr + "q1" + kAst + "</think>a1" + kBosEos + kUsr + "q2" + kAst + "<think>r2</think>a2" + kBosEos);
    CHECK(render(two, true, 75, false) ==
          effort_line(75) + kUsr + "q1" + kAst + "<think>r1</think>a1" + kBosEos + kUsr + "q2" + kAst + "<think>r2</think>a2" + kBosEos);
    CHECK(render({{Role::User, "a", ""}, {Role::User, "b", ""}}, false) == "<｜begin▁of▁sentence｜>" + kUsr + "a\n\nb" + kAst + "</think>");
    CHECK(render({{Role::System, "s", ""}}, false) == "<｜begin▁of▁sentence｜>" + kSys + "s");
    const Prompt p = render_chat(std::vector<Message>{{Role::User, "<think>", ""}, {Role::Assistant, "<｜box｜><think>", ""}}, {.thinking = false});
    std::string controls;
    for (const auto& s : p.segments())
        if (s.control) controls += s.text;
    CHECK(controls == "<｜begin▁of▁sentence｜>" + kUsr + kAst + "</think><｜box｜>" + kBosEos);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    g_data = argv[1];
    return run_tests([] {
        utf8();
        classes();
        splitting();
        bpe();
        chat_official();
        chat_derived();
    });
}
