// Parser and split-model tests on generated files.
#include <array>
#include <random>

#include "check.h"
#include "eng/gguf/model.h"
#include "gguf_builder.h"

using namespace eng::gguf;
namespace fs = std::filesystem;

namespace {

constexpr std::uint32_t F32 = 0, Q8_0 = 8;

GgufBuilder sample() {
    GgufBuilder b;
    b.str("general.architecture", "test").u32("test.block_count", 2);
    b.kv<std::int8_t>("neg", ValueType::I8, -5).kv<float>("f", ValueType::F32, 1.5f).kv<std::uint8_t>("yes", ValueType::Bool, 1);
    b.kv<std::uint64_t>("big", ValueType::U64, UINT64_MAX).kv<double>("d", ValueType::F64, 0.25);
    b.array<std::uint16_t>("ids", ValueType::U16, {1, 2, 65535}).strings("names", {"a", "", "ccc"});
    b.array<std::uint8_t>("flags", ValueType::Bool, {1, 0});
    b.tensor("a", {64, 2}, Q8_0, 0);     // 136 bytes
    b.tensor("b", {3}, F32, 160);        // 12 bytes
    return b;
}

void valid_header() {
    const Header h = parse_bytes(sample().build(192));
    CHECK(h.version == 3 && h.alignment == 32 && h.data_offset % 32 == 0);
    CHECK(h.metadata.entries().size() == 10);
    CHECK(h.metadata.at("neg").as_int() == -5);
    CHECK(h.metadata.at("f").as_float() == 1.5 && h.metadata.at("d").as_float() == 0.25);
    CHECK(h.metadata.at("yes").as_bool());
    CHECK(h.metadata.at("big").as_uint() == UINT64_MAX);
    CHECK((h.metadata.at("ids").as_int_array() == std::vector<std::int64_t>{1, 2, 65535}));
    CHECK((h.metadata.at("names").as_string_array() == std::vector<std::string>{"a", "", "ccc"}));
    CHECK((h.metadata.at("flags").as_bool_array() == std::vector<bool>{true, false}));
    CHECK(h.metadata.at("names").array_size() == 3);
    CHECK_THROWS(h.metadata.at("neg").as_uint(), Error, "negative");
    CHECK_THROWS(h.metadata.at("big").as_int(), Error, "i64 range");
    CHECK_THROWS(h.metadata.at("f").as_int(), Error, "expected an integer");
    CHECK_THROWS(h.metadata.at("nope"), Error, "missing metadata key 'nope'");
    CHECK(h.tensors.size() == 2);
    CHECK(h.tensors[0].size == 136 && h.tensors[0].offset == h.data_offset);
    CHECK(h.tensors[1].size == 12 && h.tensors[1].offset == h.data_offset + 160);

    GgufBuilder b;
    b.u32("general.alignment", 64).tensor("a", {1}, F32, 64);
    CHECK(parse_bytes(b.build(128, 64)).data_offset % 64 == 0);
}

void corrupt_headers() {
    const std::string good = sample().build(192);
    const auto patched = [&](std::size_t at, auto v) {
        std::string s = good;
        std::memcpy(s.data() + at, &v, sizeof v);
        return s;
    };
    CHECK_THROWS(parse_bytes(patched(0, 'X')), Error, "bad magic");
    CHECK_THROWS(parse_bytes(patched(4, std::uint32_t{2})), Error, "version 2");
    CHECK_THROWS(parse_bytes(patched(4, std::uint32_t{0x03000000})), Error, "big-endian");
    CHECK_THROWS(parse_bytes(patched(8, UINT64_MAX)), Error, "tensor count");
    CHECK_THROWS(parse_bytes(patched(16, UINT64_MAX)), Error, "metadata count");
    CHECK_THROWS(parse_bytes(patched(24, UINT64_MAX)), Error, "exceeds the limit");
    CHECK_THROWS(parse_bytes(patched(24, std::uint64_t{60000})), Error, "truncated");

    const auto one = [](auto&& fill) {
        GgufBuilder b;
        fill(b);
        return b.build(256);
    };
    using B = GgufBuilder;
    CHECK_THROWS(parse_bytes(one([](B& b) { b.u32("k", 1).u32("k", 2); })), Error, "duplicate metadata key");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.u32("", 1); })), Error, "empty metadata key");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.kv<std::uint8_t>("k", ValueType::Bool, 2); })), Error, "invalid bool");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.kv<std::uint32_t>("k", static_cast<ValueType>(13), 0); })), Error, "value type 13");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.array<std::uint64_t>("k", ValueType::Array, {0, 0}); })), Error, "nested arrays");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.kv("k", ValueType::Array, std::array<std::uint32_t, 3>{0, UINT32_MAX, UINT32_MAX}); })), Error, "does not fit");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.u32("general.alignment", 0); })), Error, "power of two");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.u32("general.alignment", 48); })), Error, "power of two");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {}, F32, 0); })), Error, "dimension count 0");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {1, 1, 1, 1, 1}, F32, 0); })), Error, "dimension count 5");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {4, 0}, F32, 0); })), Error, "is zero");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {4}, 31, 0); })), Error, "type id 31");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {33}, Q8_0, 0); })), Error, "not a multiple");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {std::uint64_t{1} << 40, std::uint64_t{1} << 40}, F32, 0); })), Error, "overflows");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {4}, F32, 8); })), Error, "not aligned");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {4}, F32, UINT64_MAX - 31); })), Error, "offset overflows");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {4}, F32, 0).tensor("t", {4}, F32, 32); })), Error, "duplicate tensor name");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {9}, F32, 0).tensor("u", {4}, F32, 32); })), Error, "overlap");
    CHECK_THROWS(parse_bytes(one([](B& b) { b.tensor("t", {65}, F32, 0); })), Error, "truncated file");

    Options small;
    small.max_header_bytes = 200;
    CHECK_THROWS(parse_bytes(good, small), Error, "max_header_bytes");
}

// Every cut of a valid file must be reported, and random damage must never do worse than throw Error.
void damaged_files() {
    const std::string good = sample().build(172);  // the last tensor ends exactly at the end of the file
    int accepted = 0;
    for (std::size_t n = 0; n < good.size(); ++n) {
        try {
            parse_bytes(good.substr(0, n));
            ++accepted;
        } catch (const Error&) {
        }
    }
    CHECK(accepted == 0);

    std::mt19937 rng(7);
    int rejected = 0;
    for (int i = 0; i < 200000; ++i) {
        std::string s = good;
        for (int k = 1 + static_cast<int>(rng() % 4); k > 0; --k) s[rng() % s.size()] = static_cast<char>(rng());
        try {
            parse_bytes(s);
        } catch (const Error&) {
            ++rejected;
        }
    }
    std::printf("damaged files: %d of 200000 rejected, no other outcome than success or Error\n", rejected);
    CHECK(rejected > 0);
}

void write(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << s;
}

GgufBuilder shard(int no, int count, int tensors) {
    GgufBuilder b;
    if (no == 0) b.str("general.architecture", "test").u32("test.expert_count", 4);
    b.kv<std::uint16_t>("split.no", ValueType::U16, static_cast<std::uint16_t>(no));
    b.kv<std::uint16_t>("split.count", ValueType::U16, static_cast<std::uint16_t>(count));
    b.kv<std::int32_t>("split.tensors.count", ValueType::I32, tensors);
    return b;
}

void split_model() {
    const fs::path root = fs::temp_directory_path() / ("eng_gguf_test_" + std::to_string(std::random_device{}()));
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{root};
    const fs::path a = root / "a", b = root / "b", c = root / "c";
    write(a / "m-00001-of-00003.gguf", shard(0, 3, 3).build());
    write(b / "m-00002-of-00003.gguf", shard(1, 3, 3).tensor("blk.7.ffn_up_exps.weight", {32, 2, 4}, Q8_0, 0).tensor("x", {8}, F32, 288).build(320));
    write(c / "m-00003-of-00003.gguf", shard(2, 3, 3).tensor("y", {8}, F32, 0).build(32));
    write(c / "engram.gguf", shard(3, 4, 4).tensor("z", {8}, F32, 0).build(32));

    const Model m = Model::open(a / "m-00001-of-00003.gguf", {b, c}, "engram.gguf");
    CHECK(m.files().size() == 4 && m.tensors().size() == 4);
    CHECK(m.files()[1].path == b / "m-00002-of-00003.gguf");
    CHECK(m.hparam("expert_count").as_uint() == 4);
    CHECK(m.at("y").file == 2 && m.at("z").file == 3);
    CHECK(m.find("nope") == nullptr);
    CHECK_THROWS(m.at("nope"), Error, "missing tensor");
    const Tensor& t = m.at("blk.7.ffn_up_exps.weight");
    CHECK(t.part == ExpertPart::Up && t.layer == 7 && t.expert_count == 4 && t.size == 272 && t.expert_size == 68);
    const FileRange r = Model::expert(t, 3);
    CHECK(r.file == 1 && r.offset == t.offset + 3 * 68 && r.size == 68);
    CHECK_THROWS(Model::expert(t, 4), Error, "out of range");
    CHECK_THROWS(Model::expert(m.at("x"), 0), Error, "not an expert tensor");

    CHECK(Model::open("m-00001-of-00003.gguf", {a, b, c}).tensors().size() == 3);
    CHECK_THROWS(Model::open(a / "m-00001-of-00003.gguf", {b}), Error, "file not found");
    CHECK_THROWS(Model::open(b / "m-00002-of-00003.gguf", {a, c}), Error, "expected the first shard");
    const std::vector<fs::path> all{a / "m-00001-of-00003.gguf", b / "m-00002-of-00003.gguf", c / "m-00003-of-00003.gguf"};
    CHECK_THROWS(Model::open_files({all[0], all[2], all[1]}), Error, "split.no");
    CHECK_THROWS(Model::open_files({all[0], all[1]}), Error, "split.count");
    CHECK_THROWS(Model::open_files(all, all[2]), Error, "Engram file is split");

    write(root / "bad" / "3.gguf", shard(2, 3, 3).tensor("x", {8}, F32, 0).build(32));
    CHECK_THROWS(Model::open_files({all[0], all[1], root / "bad" / "3.gguf"}), Error, "already defined");
    write(root / "bad" / "3.gguf", shard(2, 3, 3).build(32));
    CHECK_THROWS(Model::open_files({all[0], all[1], root / "bad" / "3.gguf"}), Error, "the shards hold 2 tensors");
    write(root / "bad" / "3.gguf", shard(2, 3, 3).tensor("blk.0.ffn_gate_exps.weight", {32, 2, 5}, Q8_0, 0).build(352));
    CHECK_THROWS(Model::open_files({all[0], all[1], root / "bad" / "3.gguf"}), Error, "holds 5 experts");
}

}  // namespace

int main() {
    return run_tests([] {
        valid_header();
        corrupt_headers();
        damaged_files();
        split_model();
    });
}
