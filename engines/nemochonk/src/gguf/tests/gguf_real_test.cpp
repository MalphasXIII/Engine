// Tests on the headers of DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S. usage: gguf_real_test <directory with s1..s5, engram, dspark>
#include <map>

#include "check.h"
#include "eng/gguf/model.h"

using namespace eng::gguf;
namespace fs = std::filesystem;

static fs::path g_dir;

static void body() {
    Options cut;
    cut.header_only = true;
    std::vector<fs::path> shards;
    for (int i = 1; i <= 5; ++i) shards.push_back(g_dir / ("s" + std::to_string(i) + ".gguf"));
    const Model m = Model::open_files(shards, g_dir / "engram.gguf", cut);

    CHECK(m.files().size() == 6 && m.tensors().size() == 1043);
    CHECK(m.arch() == "deepseek41");
    CHECK(m.hparam("block_count").as_uint() == 40);
    CHECK(m.hparam("expert_count").as_uint() == 384);
    CHECK(m.hparam("embedding_length").as_uint() == 5120);
    CHECK(m.metadata().at("tokenizer.ggml.tokens").array_size() == 129280);
    CHECK(m.metadata().at("tokenizer.ggml.merges").array_size() == 127741);

    // Independent check of the type table: the files are packed without holes, so the size computed
    // from the traits, padded to 32 bytes, must give the next tensor's offset exactly.
    std::map<std::string, int> confirmed;
    const auto padded = [](std::uint64_t n) { return (n + 31) / 32 * 32; };
    // Sizes published by the Hugging Face file listing. They confirm the last tensor of each file.
    const std::uint64_t published[] = {5779749, 20674880256, 19119145088, 39443632000, 24596993728, 110595290720};
    std::vector<std::uint64_t> next(6);
    for (std::size_t f = 0; f < 6; ++f) next[f] = m.files()[f].data_offset;
    for (const Tensor& t : m.tensors()) {
        CHECK(t.offset == next[t.file]);
        next[t.file] = t.offset + padded(t.size);
        ++confirmed[type_name(t.type)];
    }
    for (std::size_t f = 1; f < 6; ++f) CHECK(next[f] == published[f]);
    CHECK(fs::file_size(shards[0]) == published[0]);
    std::printf("tensors whose size matches the file layout:");
    for (const auto& [name, n] : confirmed) std::printf(" %s=%d", name.c_str(), n);
    std::printf("\n");

    int experts = 0;
    for (const Tensor& t : m.tensors()) {
        if (t.part == ExpertPart::None) continue;
        ++experts;
        CHECK(t.expert_count == 384 && t.expert_size * 384 == t.size);
        const FileRange last = Model::expert(t, 383);
        CHECK(last.offset + last.size == t.offset + t.size);
    }
    CHECK(experts == 120);
    const Tensor& q1 = m.at("blk.0.ffn_down_exps.weight");
    CHECK(q1.type == Type::Q1_0 && q1.part == ExpertPart::Down && q1.expert_size == 2304 * 5120 / 128 * 18);

    // Without header-only mode the cut files must be refused.
    CHECK_THROWS(read_header(shards[1]), Error, "truncated file");
    CHECK(read_header(shards[0]).tensors.empty());  // shard 1 is complete
    // This copy is cut in the middle of the metadata, which header-only mode does not excuse.
    CHECK_THROWS(read_header(g_dir / "dspark.gguf", cut), Error, "truncated");
}

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        std::printf("skipped: ENG_TEST_DATA is empty\n");
        return 77;
    }
    g_dir = argv[1];
    return run_tests(body);
}
