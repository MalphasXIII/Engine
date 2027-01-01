// The whole attention sublayer on a synthetic model of the real attention shape, against eng_model:
// every layer receives the normalised input of the reference, so errors do not add up between layers,
// but the state is the one the GPU built itself.
#include <algorithm>
#include <cmath>
#include <filesystem>

#include "eng/gattn/attention.h"
#include "eng/model/transformer.h"
#include "gpu_test.h"
#include "synthetic.h"

using namespace vkt;
using namespace eng;
using namespace eng::gattn;
namespace fs = std::filesystem;

struct MemoryReader : model::FileReader {
    std::vector<char> bytes;
    explicit MemoryReader(const fs::path& p) : bytes(fs::file_size(p)) {
        std::ifstream f(p, std::ios::binary);
        f.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    using FileReader::read;
    void read(std::span<const model::FileRead> reads) override {
        for (const auto& r : reads) std::memcpy(r.out, bytes.data() + r.offset, r.size);
    }
};

struct Reference {
    std::vector<std::vector<std::map<std::string, Floats>>> pos;     // [position][layer][name]; compressed ones at the group's last token
    std::vector<std::vector<std::vector<std::int32_t>>> selection;   // [position][layer]
};

int main(int argc, char** argv) {
    const Args args(argc, argv);
    Synthetic syn;
    syn.dim = 512, syn.heads = 64, syn.head_dim = 512, syn.rope_dim = 64, syn.q_rank = 128, syn.o_groups = 8, syn.o_rank = 64, syn.window = 128;
    syn.index_heads = 32, syn.index_dim = 128, syn.top_k = 40, syn.candidate_blocks = 12, syn.block_size = 4;
    syn.rope_base = 10000, syn.compress_base = 160000;
    const fs::path file = fs::temp_directory_path() / ("gattn_synthetic_" + std::to_string(args.validation) + ".gguf");
    syn.write(file);
    auto gguf = gguf::Model::open(file);
    model::Options mo;
    mo.files = std::make_shared<MemoryReader>(file);
    model::Transformer ref(gguf, mo);
    const model::Config& cfg = ref.config();
    const int layers = cfg.n_layers, kTokens = args.validation ? 60 : 300;

    Reference want;
    want.pos.assign(kTokens, std::vector<std::map<std::string, Floats>>(layers));
    want.selection.assign(kTokens, std::vector<std::vector<std::int32_t>>(layers));
    ref.hooks().tensor = [&](const model::TensorEvent& e) {
        if (e.layer < 0) return;
        const std::string name = e.name;
        const bool grouped = name == "compressed_latent" || name == "compressed_kv" || name == "index_k";
        std::size_t width = 1;
        for (std::size_t i = 1; i < e.shape.size(); ++i) width *= static_cast<std::size_t>(e.shape.begin()[i]);
        const int step = grouped ? cfg.ratio[e.layer] : 1;
        for (std::int64_t i = 0; i < *e.shape.begin(); ++i)
            want.pos[e.first_position + i * step + step - 1][e.layer][name].assign(e.data + i * width, e.data + (i + 1) * width);
    };
    ref.hooks().selection = [&](const model::SelectionEvent& e) { want.selection[e.position][e.layer].assign(e.compressed.begin(), e.compressed.end()); };
    std::vector<std::int32_t> tokens;
    Rng r(16);
    for (int i = 0; i < kTokens; ++i) tokens.push_back(static_cast<std::int32_t>(r.bits() % 50));
    auto state = ref.new_state();
    for (int i = 0; i < kTokens; i += 50) ref.forward(state, std::span(tokens).subspan(i, std::min(50, kTokens - i)), model::Logits::None);

    auto dev = must(Device::create(device_options(args)), "device");
    {
        auto k = must(Kernels::create(*dev), "kernels");
        gops::Shape shape;
        shape.dim = 512;
        auto stream = must(gops::StreamOps::create(*k, shape), "stream");
        auto dense = must(gops::DenseRunner::create(*k, {512, 32ull << 20, 3}), "dense");
        auto core = must(AttentionCore::create(*k), "core");

        // Weights, straight from the file.
        MemoryReader& bytes = static_cast<MemoryReader&>(*mo.files);
        auto up = must(dev->buffer(bytes.bytes.size(), Memory::Upload), "upload"), weights = must(dev->buffer(bytes.bytes.size(), Memory::Device), "weights");
        std::memcpy(up.mapped(), bytes.bytes.data(), bytes.bytes.size());
        auto c = must(dev->cmd(0), "cmd");
        must(c.begin(), "begin");
        c.copy(up, 0, weights, 0, bytes.bytes.size());
        c.barrier();
        must(c.end(), "end");
        must(dev->wait(must(dev->submit(0, c), "submit")), "wait");
        std::vector<LayerWeights> lw(layers);
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto at = [&](const char* n) { return weights.address() + gguf.at(p + n).offset; };
            const auto mat = [&](const char* n) {
                const auto& t = gguf.at(p + n);
                std::uint64_t rows = 1;
                for (std::size_t i = 1; i < t.dims.size(); ++i) rows *= t.dims[i];
                return Matrix{at(n), static_cast<WType>(static_cast<std::uint32_t>(t.type)), static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(t.dims[0])};
            };
            LayerWeights& w = lw[l];
            w.q_a = mat("attn_q_a.weight"), w.q_b = mat("attn_q_b.weight"), w.kv = mat("attn_kv.weight"), w.o_a = mat("attn_output_a.weight"), w.o_b = mat("attn_output_b.weight");
            w.q_norm = at("attn_q_a_norm.weight"), w.kv_norm = at("attn_kv_a_norm.weight"), w.sink = at("attn_sinks.weight");
            if (cfg.ratio[l] > 0 && cfg.is_kv_source(l)) {
                w.comp_kv = mat("attn_compressor_kv.weight"), w.index_k = mat("indexer.attn_k.weight");
                if (cfg.ratio[l] > 1) w.comp_gate = mat("attn_compressor_gate.weight");
                w.comp_norm = at("attn_compressor_norm.weight"), w.index_k_norm = at("indexer.k_norm.weight");
            }
            if (cfg.ratio[l] > 0 && cfg.is_index_source(l)) w.index_q = mat("indexer.attn_q_b.weight"), w.index_weight = mat("indexer.proj.weight");
        }
        Options o;
        o.context_max = 1024;
        auto att = must(Attention::create(*k, *stream, *dense, *core, cfg, lw, o), "attention");
        const auto before = dev->budget().ours;
        std::printf("state: %.1f MB\n", static_cast<double>(Attention::state_bytes(cfg, 1024)) / 1e6);

        Gpu g(*dev);
        auto down = must(dev->buffer(64ull << 20, Memory::Readback), "taps");
        struct Tapped { std::string name; int layer; std::uint64_t at; std::uint32_t npos, width; };
        std::vector<Tapped> taps;
        std::uint64_t used = 0;
        att->set_tap([&](Cmd& cmd, const TapEvent& e) {
            const std::uint64_t n = std::uint64_t{e.npos} * e.width * 4;
            cmd.copy(*e.buffer, e.offset, down, used, n);
            taps.push_back({e.name, e.layer, used, e.npos, e.width});
            used += n;
        });
        std::map<std::string, std::pair<std::size_t, std::size_t>> rounded;     // different, total
        std::size_t common = 0, selected = 0;
        std::vector<std::vector<char>> dirty(layers, std::vector<char>(kTokens, 0));
        bool compressed_dirty = false;
        std::size_t strict = 0, loose = 0;
        const auto pass = [&](std::int64_t first, std::uint32_t n) {
            g.reset();
            taps.clear(), used = 0;
            Floats x;
            for (int l = 0; l < layers; ++l)
                for (std::uint32_t i = 0; i < n; ++i) { const auto& v = want.pos[first + i][l]["attn_in"]; x.insert(x.end(), v.begin(), v.end()); }
            const std::uint64_t in = g.put(x), out = g.space(x.size() * 4);
            dense->begin();
            must(att->begin_pass(n), "begin_pass");
            const Floats y = g.run([&](Cmd& cmd) {
                for (int l = 0; l < layers; ++l)
                    if (auto s = att->record(cmd, l, g.addr(in) + std::uint64_t{l * n} * 512 * 4, g.addr(out) + std::uint64_t{l * n} * 512 * 4); !s.ok()) return s;
                return Status{};
            }, out, x.size());
            att->end_pass(true);
            std::vector<std::vector<char>> same(layers, std::vector<char>(n, 1));   // is the state seen by this position the reference's?
            const auto compare_out = [&](const char* name, const Floats& a, const Floats& b, int l, double rel) {
                const std::size_t w = a.size() / n;
                for (std::uint32_t i = 0; i < n; ++i) {
                    const Floats x(&a[i * w], &a[i * w] + w), z(&b[i * w], &b[i * w] + w);
                    if (same[l][i]) check(name, x, z, 1, rel, 1e-3), ++strict;
                    else check((std::string(name) + ", other state").c_str(), x, z, 1, .3, 10), ++loose;
                }
            };
            const auto outputs = [&] {
            for (int l = 0; l < layers; ++l) {
                Floats a(&y[l * n * 512], &y[l * n * 512] + n * 512), b;
                for (std::uint32_t i = 0; i < n; ++i) { const auto& v = want.pos[first + i][l]["attn_out"]; b.insert(b.end(), v.begin(), v.end()); }
                compare_out("attn_out", a, b, l, 2e-5);
            }
            };
            const Floats* counts = nullptr;
            Floats last_counts;
            for (const auto& t : taps) {
                Floats a(std::size_t{t.npos} * t.width), b;
                std::memcpy(a.data(), static_cast<char*>(down.mapped()) + t.at, a.size() * 4);
                if (t.name == "selection_counts") { last_counts = a; counts = &last_counts; continue; }
                if (t.name == "selection") {
                    for (std::uint32_t i = 0; i < t.npos; ++i) {
                        const auto& w = want.selection[first + i][t.layer];
                        std::uint32_t count;
                        std::memcpy(&count, &(*counts)[i], 4);
                        CHECK(count == w.size());
                        std::vector<std::int32_t> got(std::min<std::uint32_t>(count, 512)), both;
                        std::memcpy(got.data(), &a[i * t.width], got.size() * 4);
                        CHECK(std::is_sorted(got.begin(), got.end()));
                        std::set_intersection(got.begin(), got.end(), w.begin(), w.end(), std::back_inserter(both));
                        common += both.size(), selected += w.size();
                        if (both.size() != w.size())
                            for (int l = t.layer; l < layers; ++l) if (cfg.index_source[l] == t.layer) same[l][i] = 0;
                    }
                    continue;
                }
                const bool grouped = t.name == "compressed_latent" || t.name == "compressed_kv" || t.name == "index_k";
                const std::int64_t ratio = grouped ? cfg.ratio[t.layer] : 1, group = first / ratio;
                for (std::uint32_t i = 0; i < t.npos; ++i) {
                    const auto& v = want.pos[(group + i) * ratio + ratio - 1][t.layer][t.name];
                    CHECK(v.size() == t.width);
                    b.insert(b.end(), v.begin(), v.end());
                }
                if (t.name == "compressed_latent" || t.name == "attn_q") check(t.name.c_str(), a, b, t.npos, 5e-6, 1e-4);
                else if (t.name == "attn_values") compare_out("attn_values", a, b, t.layer, 1e-5);
                else {
                    auto& e = rounded[t.name];
                    e.second += a.size();
                    for (std::size_t i = 0; i < a.size(); ++i) e.first += a[i] != b[i];
                    for (std::uint32_t i = 0; i < t.npos; ++i) {
                        const bool differs = !std::equal(&a[i * t.width], &a[i * t.width] + t.width, &b[i * t.width]);
                        if (t.name == "window_kv") {
                            dirty[t.layer][first + i] = differs;
                            for (std::int64_t q = std::max<std::int64_t>(first + i - 127, 0); q <= first + i; ++q) if (dirty[t.layer][q]) same[t.layer][i] = 0;
                        }
                        if (t.name == "compressed_kv" && differs) compressed_dirty = true;
                    }
                }
            }
            outputs();
            CHECK(!compressed_dirty);                    // never seen; the comparison above does not handle it
        };
        // Random passes, with random steps back.
        std::int64_t at = 0;
        int back = 0, steps = 0;
        while (at < kTokens && g_failures < 20) {
            const auto n = static_cast<std::uint32_t>(std::min<std::int64_t>(1 + static_cast<std::int64_t>(r.bits() % 8), kTokens - at));
            pass(at, n);
            CHECK(att->size() == at + n);
            at += n;
            ++steps;
            if (r.bits() % 3 == 0 && at < kTokens) {
                const std::int64_t low = att->min_size(), to = low + static_cast<std::int64_t>(r.bits() % static_cast<std::uint64_t>(at - low + 1));
                if (low > 0) CHECK(!att->truncate(low - 1).ok());
                CHECK(!att->truncate(at + 1).ok());
                must(att->truncate(to), "truncate");
                at = to;
                ++back;
            }
        }
        must(att->truncate(0), "truncate(0)");
        pass(0, 8);
        CHECK(!att->begin_pass(9).ok());
        CHECK(att->begin_pass(1).ok());
        CHECK(!att->truncate(0).ok());
        att->end_pass(false);
        CHECK(!att->begin_pass(1).ok());
        must(att->truncate(0), "truncate(0) after a failure");
        pass(0, 3);
        std::printf("outputs compared with the same state %zu, with another %zu\n", strict, loose);
        CHECK(strict > loose);
        std::printf("%d passes, %d steps back; groups in common %zu of %zu\n", steps, back, common, selected);
        CHECK(static_cast<double>(common) >= .995 * static_cast<double>(selected));
        for (const auto& [name, e] : rounded) {
            std::printf("%s: %zu of %zu rounded values differ\n", name.c_str(), e.first, e.second);
            CHECK(e.first * 2000 <= e.second);
        }
        (void)before;
    }
    fs::remove(file);
    return finish(*dev, args);
}
