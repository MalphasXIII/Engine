// The whole engine on a synthetic model with the real attention shape, against eng_model.
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <thread>

#include "../src/access.h"
#include "../tools/rig.h"
#include "eng/model/transformer.h"
#include "gpu_test.h"
#include "synthetic.h"

using namespace vkt;
using namespace eng;
using namespace eng::gmodel;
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
    std::vector<core::Token> tokens;
    std::vector<std::vector<std::map<std::string, Floats>>> pos;   // [position][layer][name]
    std::vector<std::vector<std::map<int, float>>> routing;        // [position][layer]: expert -> weight
    std::vector<std::vector<std::vector<std::int32_t>>> selection;  // [position][layer]
    std::vector<Floats> logits;
};

// Steps already covered by the attention test.
static bool skipped_step(const std::string& n) { return n == "attn_q" || n == "attn_values" || n == "compressed_latent"; }
// State: rounded values, equal except when the unrounded one sits on the edge between two. From then on
// the attention of that layer works on another state, and its results are compared apart.
static bool state_step(const std::string& n) { return n == "window_kv" || n == "compressed_kv" || n == "index_k" || n == "index_q"; }
static bool grouped(const std::string& n) { return n == "compressed_kv" || n == "index_k"; }

struct Worst { double rel = 0, max = 0; };
using Table = std::map<std::string, Worst>;

static void print(const char* title, const Table& t) {
    std::printf("%s\n", title);
    for (const auto& [name, w] : t) std::printf("  %-16s relative %.1e  max %.1e\n", name.c_str(), w.rel, w.max);
}

// Runs the reference tokens in the given passes, every layer fed with the reference stream.
static Table isolated(Device& dev, Rig& rig, const Reference& ref, const std::vector<int>& cuts, std::map<std::string, std::size_t>& where) {
    GpuModel& m = *rig.model;
    const std::size_t hc = static_cast<std::size_t>(rig.cfg.hc), dim = static_cast<std::size_t>(rig.cfg.dim);
    auto down = must(dev.buffer(256ull << 20, Memory::Readback), "taps");
    struct Tapped { std::string name; int layer; std::uint64_t at; std::uint32_t n, width; };
    std::vector<Tapped> taps;
    std::uint64_t used = 0;
    m.set_tap([&](Cmd& c, const gattn::TapEvent& e) {
        if (skipped_step(e.name)) return;
        const std::uint64_t bytes = std::uint64_t{e.npos} * e.width * 4;
        c.copy(*e.buffer, e.offset, down, used, bytes);
        taps.push_back({e.name, e.layer, used, e.npos, e.width});
        used += bytes;
    });
    std::int64_t first = 0;
    Access::set_inject(m, [&](int l, std::uint32_t n, float* stream, float* pre) {
        if (l == 0) return false;
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto& r = ref.pos[static_cast<std::size_t>(first) + i][static_cast<std::size_t>(l - 1)];
            std::memcpy(stream + i * hc * dim, r.at("layer_out").data(), hc * dim * 4);
            std::memcpy(pre + i * hc, r.at("hc_ffn_pre").data(), hc * 4);
        }
        return true;
    });
    std::size_t routes = 0, other = 0;
    Access::set_applied(m, [&](const Applied& a) {
        ++where[a.on_gpu ? "VRAM" : "RAM"];
        for (int i = 0; i < 8; ++i) {
            if (!(a.mask >> i & 1)) continue;
            const auto& r = ref.routing[static_cast<std::size_t>(first + i)][static_cast<std::size_t>(a.layer)];
            const auto it = r.find(a.expert);
            ++routes;
            if (it == r.end()) ++other;
            else CHECK(std::fabs(it->second - a.weight[static_cast<std::size_t>(i)]) < 1e-4f);
        }
    });
    Table t;
    m.truncate(0);
    const auto layers = static_cast<std::size_t>(rig.cfg.n_layers);
    std::vector<char> other_state(layers, 0), other_groups(layers, 0);
    std::size_t strict = 0, loose = 0;
    for (int n : cuts) {
        taps.clear(), used = 0;
        const auto at = static_cast<std::size_t>(first);
        Floats logits(static_cast<std::size_t>(n) * m.vocab());
        m.forward({&ref.tokens[at], static_cast<std::size_t>(n)}, n, logits);
        const auto add = [&](const std::string& name, const float* a, const Floats& r) {
            const Diff d = compare(a, r.data(), r.size());
            Worst& w = t[name];
            w.rel = std::max(w.rel, d.rel), w.max = std::max(w.max, d.max);
        };
        std::vector<std::array<char, 8>> dirty(layers);
        const std::uint32_t* counts = nullptr;
        for (const Tapped& x : taps) {
            if (x.layer < 0) continue;
            const auto l = static_cast<std::size_t>(x.layer);
            const char* bytes = static_cast<const char*>(down.mapped()) + x.at;
            if (x.name == "selection_counts") { counts = reinterpret_cast<const std::uint32_t*>(bytes); continue; }
            const std::size_t ratio = grouped(x.name) ? static_cast<std::size_t>(rig.cfg.ratio[l]) : 1;
            for (std::uint32_t i = 0; i < x.n; ++i) {
                if (x.name == "selection") {
                    const auto& s = ref.selection[at + i][l];
                    if (counts[i] != s.size() || std::memcmp(bytes + std::size_t{i} * x.width * 4, s.data(), s.size() * 4))
                        for (std::size_t k = l; k < layers; ++k) if (rig.cfg.index_source[k] == x.layer) dirty[k][i] = 1;
                    continue;
                }
                const std::size_t where_ref = (at / ratio + i) * ratio + ratio - 1;
                const auto& r = ref.pos[where_ref][l].at(x.name);
                const float* a = reinterpret_cast<const float*>(bytes) + std::size_t{i} * x.width;
                CHECK(r.size() == x.width);
                if (r.size() != x.width) continue;
                if (state_step(x.name)) {
                    if (std::equal(r.begin(), r.end(), a)) continue;
                    if (x.name == "window_kv") other_state[l] = 1;
                    if (grouped(x.name)) other_groups[l] = 1;
                    // index_q: only its effect on the selection counts.
                    continue;
                }
                if (x.name == "attn_out") {
                    if (other_state[l] || (rig.cfg.kv_source[l] >= 0 && other_groups[static_cast<std::size_t>(rig.cfg.kv_source[l])])) dirty[l][i] = 1;
                    ++(dirty[l][i] ? loose : strict);
                }
                add(dirty[l][i] ? x.name + " *" : x.name, a, r);
            }
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) add("logits", &logits[i * m.vocab()], ref.logits[at + i]);
        first += n;
    }
    std::printf("  layers and positions with the state of the reference: %zu, with another (*): %zu\n", strict, loose);
    CHECK(strict > 0);
    CHECK(routes > 0 && other * 1000 <= routes);
    if (other) std::printf("  %zu of %zu experts differ from the reference\n", other, routes);
    m.set_tap({});
    Access::set_inject(m, {});
    Access::set_applied(m, {});
    m.truncate(0);
    return t;
}

static void expect(const Table& t, const std::map<std::string, double>& limits, double other) {
    for (const auto& [name, w] : t) {
        const auto it = limits.find(name);
        const double limit = name.ends_with('*') ? 5e-2 : it == limits.end() ? other : it->second;
        if (w.rel > limit) std::printf("FAIL %s: relative %.2e, limit %.0e\n", name.c_str(), w.rel, limit), ++g_failures;
    }
}

static std::vector<int> random_cuts(int total, Rng& r) {
    std::vector<int> c;
    for (int at = 0; at < total;) c.push_back(std::min(total - at, 1 + static_cast<int>(r.bits() % 8))), at += c.back();
    return c;
}

static int error_code(const std::function<void()>& f) {
    try { f(); } catch (const core::Error& e) { std::printf("  expected error %d: %s\n", e.code(), e.what()); return e.code(); }
    return 0;
}

static int run(int argc, char** argv) {
    const Args args(argc, argv);
    Synthetic syn;
    syn.dim = 512, syn.heads = 64, syn.head_dim = 512, syn.rope_dim = 64, syn.q_rank = 128, syn.o_groups = 8, syn.o_rank = 64, syn.window = 128;
    syn.index_heads = 32, syn.index_dim = 128, syn.top_k = 40, syn.candidate_blocks = 12, syn.block_size = 4;
    syn.rope_base = 10000, syn.compress_base = 160000;
    syn.experts = 20, syn.active = 6, syn.ffn = 256, syn.clamp = 10, syn.q1_experts = true, syn.bf16_router = true;
    const fs::path file = fs::path(args.rest.at(0)) / (args.validation ? "gmodel_v.gguf" : "gmodel.gguf");
    syn.write(file);
    syn.tensors.clear();
    const auto gguf = gguf::Model::open(file);
    const int kTokens = args.validation ? 24 : 90;

    Reference ref;
    Rng r(19);
    for (int i = 0; i < kTokens; ++i) ref.tokens.push_back(static_cast<core::Token>(r.bits() % 50));
    {
        model::Options mo;
        mo.files = std::make_shared<MemoryReader>(file);
        model::Transformer t(gguf, mo);
        const auto layers = static_cast<std::size_t>(t.config().n_layers);
        ref.pos.assign(static_cast<std::size_t>(kTokens), std::vector<std::map<std::string, Floats>>(layers));
        ref.routing.assign(static_cast<std::size_t>(kTokens), std::vector<std::map<int, float>>(layers));
        t.hooks().tensor = [&](const model::TensorEvent& e) {
            if (e.layer < 0 || skipped_step(e.name)) return;
            std::size_t width = 1;
            for (std::size_t i = 1; i < e.shape.size(); ++i) width *= static_cast<std::size_t>(e.shape.begin()[i]);
            const std::int64_t step = grouped(e.name) ? t.config().ratio[e.layer] : 1;   // a group: at its last token
            for (std::int64_t i = 0; i < *e.shape.begin(); ++i)
                ref.pos[static_cast<std::size_t>(e.first_position + i * step + step - 1)][static_cast<std::size_t>(e.layer)][e.name].assign(e.data + i * static_cast<std::int64_t>(width), e.data + (i + 1) * static_cast<std::int64_t>(width));
        };
        t.hooks().routing = [&](const model::RoutingEvent& e) {
            for (std::size_t i = 0; i < e.experts.size(); ++i)
                ref.routing[static_cast<std::size_t>(e.first_position) + i / static_cast<std::size_t>(e.per_position)][static_cast<std::size_t>(e.layer)][e.experts[i]] = e.weights[i];
        };
        ref.selection.assign(static_cast<std::size_t>(kTokens), std::vector<std::vector<std::int32_t>>(layers));
        t.hooks().selection = [&](const model::SelectionEvent& e) {
            ref.selection[static_cast<std::size_t>(e.position)][static_cast<std::size_t>(e.layer)].assign(e.compressed.begin(), e.compressed.end());
        };
        auto state = t.new_state();
        const auto out = t.forward(state, ref.tokens, model::Logits::All);
        for (int i = 0; i < kTokens; ++i) ref.logits.emplace_back(out.logits.begin() + i * 50, out.logits.begin() + (i + 1) * 50);
    }
    std::printf("reference ready: %d tokens\n", kTokens);
    // Random weights make this model chaotic: a change of a few millionths flips the rounding of a stored
    // value or the choice of an expert, and the logits move by percents. The free-running engine is
    // therefore compared with what the reference does to itself when one norm moves by 3e-6, the size of
    // the error of one step on the GPU.
    double yardstick = 0;
    {
        auto reader = std::make_shared<MemoryReader>(file);
        const auto& norm = gguf.at("blk.0.attn_norm.weight");
        for (std::uint64_t k = 0; k < norm.size / 4; ++k) {
            float v;
            std::memcpy(&v, reader->bytes.data() + norm.offset + k * 4, 4);
            v *= 1 + (k % 2 ? 3e-6f : -3e-6f);
            std::memcpy(reader->bytes.data() + norm.offset + k * 4, &v, 4);
        }
        model::Options mo;
        mo.files = reader;
        model::Transformer t(gguf, mo);
        auto state = t.new_state();
        const auto out = t.forward(state, ref.tokens, model::Logits::All);
        std::vector<double> d;
        for (int k = 0; k < kTokens; ++k) d.push_back(compare(&out.logits[static_cast<std::size_t>(k) * 50], ref.logits[static_cast<std::size_t>(k)].data(), 50).rel);
        std::sort(d.begin(), d.end());
        yardstick = d[d.size() / 2];
        std::printf("reference against itself after a change of 3e-6: median %.1e, worst %.1e\n", yardstick, d.back());
    }

    auto dev = must(Device::create(device_options(args)), "device");
    std::uint64_t slot = 0;
    for (std::uint32_t l = 0; l < 9; ++l) slot = std::max<std::uint64_t>(slot, memio::expert_slot_bytes(gguf, static_cast<int>(l)));
    const std::uint64_t all = 9 * 20 * (slot + 4096);
    std::vector<Floats> whole;                                      // logits of the free-running engine
    std::map<std::string, std::size_t> where;
    {
        std::printf("-- every expert in VRAM, unrounded activations\n");
        RigOptions o;
        o.vram_experts = all, o.ram_experts = 96 * (slot + 4096);
        o.model.context_max = 1024, o.model.expert_act = Act::F32;
        const std::uint64_t before = dev->budget().ours, planned = GpuModel::vram_bytes(gguf, o.model);
        Rig rig(*dev, gguf, o);
        std::printf("GpuModel::vram_bytes %.1f MB; device total now %.1f MB\n", static_cast<double>(planned) / 1e6, static_cast<double>(dev->budget().ours - before) / 1e6);
        rig.store.warm_up();
        const Table t = isolated(*dev, rig, ref, random_cuts(kTokens, r), where);
        print("each layer fed with the reference:", t);
        std::printf("experts computed: %zu in VRAM, %zu in RAM\n", where["VRAM"], where["RAM"]);
        CHECK(where["RAM"] == 0 && where["VRAM"] > 0);
        expect(t, {{"attn_out", 5e-5}, {"hc_ffn_pre", 2e-5}}, 1e-5);   // hc_ffn_pre: see README

        // Free running: any cut, any step back, new conversations.
        GpuModel& m = *rig.model;
        const auto step = [&](std::int64_t at, int n) {
            Floats l(static_cast<std::size_t>(n) * 50);
            m.forward({&ref.tokens[static_cast<std::size_t>(at)], static_cast<std::size_t>(n)}, n, l);
            return l;
        };
        for (int at = 0; at < kTokens; at += 8) {
            const int n = std::min(8, kTokens - at);
            const Floats l = step(at, n);
            for (int i = 0; i < n; ++i) whole.emplace_back(l.begin() + i * 50, l.begin() + (i + 1) * 50);
        }
        rig.stream->set_overlap(false);                             // the same bits with every step on its own
        m.truncate(0);
        std::size_t other = 0;
        for (int at = 0; at < kTokens; at += 8) {
            const int n = std::min(8, kTokens - at);
            const Floats l = step(at, n);
            for (int i = 0; i < n; ++i) other += std::memcmp(&l[static_cast<std::size_t>(i) * 50], whole[static_cast<std::size_t>(at + i)].data(), 200) != 0;
        }
        rig.stream->set_overlap(true);                              // and on for the rest of this rig
        std::printf("steps side by side or one after another: %zu of %d rows of logits differ\n", other, static_cast<int>(kTokens));
        CHECK(other == 0);
        std::vector<double> chain, cut;
        for (int i = 0; i < kTokens; ++i) {
            const Diff d = compare(whole[static_cast<std::size_t>(i)].data(), ref.logits[static_cast<std::size_t>(i)].data(), 50);
            chain.push_back(d.rel);
        }
        for (int round = 0; round < (args.validation ? 1 : 4); ++round) {
            m.truncate(0);
            CHECK(m.size() == 0 && m.min_size() == 0);
            std::int64_t at = 0;
            while (at < kTokens) {
                const int n = static_cast<int>(std::min<std::int64_t>(1 + static_cast<std::int64_t>(r.bits() % 8), kTokens - at));
                if (r.bits() % 4 == 0) {
                    m.forward({&ref.tokens[static_cast<std::size_t>(at)], static_cast<std::size_t>(n)}, 0, {});   // prompt pass
                } else {
                    const Floats l = step(at, n);
                    for (int i = 0; i < n; ++i) cut.push_back(compare(&l[static_cast<std::size_t>(i) * 50], whole[static_cast<std::size_t>(at + i)].data(), 50).rel);
                }
                at += n;
                CHECK(m.size() == at);
                if (r.bits() % 3 == 0 && at < kTokens) {
                    at = m.min_size() + static_cast<std::int64_t>(r.bits() % static_cast<std::uint64_t>(at - m.min_size() + 1));
                    m.truncate(at);
                }
            }
        }
        const auto show = [](const char* what, std::vector<double> v) {
            std::sort(v.begin(), v.end());
            std::printf("free running, logits against %s: median %.1e, 90 %% %.1e, worst %.1e\n", what, v[v.size() / 2], v[v.size() * 9 / 10], v.back());
            return v[v.size() / 2];
        };
        const double a = show("the reference", chain), b = show("another cut", cut);
        CHECK(a < 3 * yardstick && b < 3 * yardstick);
        CHECK(chain[0] < 1e-4);

        CHECK(error_code([&] { m.forward({}, 0, {}); }) == ENG_E_INVALID);
        CHECK(error_code([&] { m.truncate(m.size() + 1); }) == ENG_E_INVALID);
        CHECK(error_code([&] { rig.load(*dev, gguf, o.model, [](std::uint64_t done, std::uint64_t total) { return done < total / 2; }); }) == ENG_E_CANCELLED);
        rig.load(*dev, gguf, o.model, {});
        const core::Token one = ref.tokens[0];
        Floats l(50);
        rig.model->forward({&one, 1}, 1, l);
        CHECK(compare(l.data(), whole[0].data(), 50).rel < 1e-4);
    }
    {
        std::printf("-- experts spread over VRAM, RAM and SSD, int8 activations\n");
        std::atomic<bool> refuse{false};
        std::atomic<int> delay_us{0};
        RigOptions o;
        o.vram_experts = 40 * (slot + 4096), o.ram_experts = 97 * (slot + 4096);
        o.model.context_max = 1024;
        o.fault = [&](const io::FaultPoint&) {
            if (const int d = delay_us) std::this_thread::sleep_for(std::chrono::microseconds(d));
            io::Fault f;
            if (refuse) f.error = 23;
            return f;
        };
        Rig rig(*dev, gguf, o);
        rig.store.warm_up();
        where.clear();
        rig.store.reset_stats();
        const Table t = isolated(*dev, rig, ref, random_cuts(kTokens, r), where);
        print("each layer fed with the reference:", t);
        const auto s = rig.store.timing();
        std::printf("experts computed: %zu in VRAM, %zu in RAM, of which %llu read from the SSD\n", where["VRAM"], where["RAM"], static_cast<unsigned long long>(s.demand_reads));
        CHECK(where["VRAM"] > 0 && where["RAM"] > 0 && s.demand_reads > 0);
        expect(t, {{"attn_out", 5e-5}, {"ffn_out", 3e-2}, {"layer_out", 3e-2}, {"logits", 5e-2}}, 2e-5);   // int8 experts

        GpuModel& m = *rig.model;
        const std::map<std::string, double> rounded = {{"attn_out", 5e-5}, {"ffn_out", 3e-2}, {"layer_out", 3e-2}, {"logits", 5e-2}};
        const auto right_again = [&] { expect(isolated(*dev, rig, ref, {5, 8, 3}, where), rounded, 2e-5); };

        {   // Without a tap the experts of the processor are added inside hc_expand. The bits depend on where each expert is
            // computed, which changes from pass to pass: one pair with the same placement is enough, a mistake would give none.
            double nearest = 1;
            for (int round = 0; round < 12 && nearest > 0; ++round) {
                Floats l[2] = {Floats(400), Floats(400)};
                for (const bool on : {false, true}) {
                    rig.stream->set_overlap(on);
                    m.truncate(0);
                    m.forward({ref.tokens.data(), 8}, 8, l[on]);
                }
                nearest = std::min(nearest, compare(l[1].data(), l[0].data(), 400).rel);
            }
            std::printf("experts of the processor added on the way: nearest logits differ by %.1e\n", nearest);
            CHECK(nearest == 0);
        }

        // Approximate mode with a slow disk: what is applied is what the statistics say.
        delay_us = 3000;
        rig.chooser.reset_stats();
        double applied = 0;
        std::size_t positions = 0;
        Access::set_applied(m, [&](const Applied& a) { for (float w : a.weight) applied += w; });
        m.set_mode(core::Mode::Approx, .35f);
        m.truncate(0);
        for (int at = 0; at + 4 <= kTokens; at += 4) {
            Floats l(50);
            m.forward({&ref.tokens[static_cast<std::size_t>(at)], 4}, 1, l);
            for (float v : l) CHECK(std::isfinite(v));
            positions += 4 * 9;
        }
        const auto st = rig.chooser.stats();
        const double expected = static_cast<double>(rig.cfg.route_scale) * (static_cast<double>(positions) - st.skipped_weight);
        std::printf("approximate mode: %llu of %llu experts skipped; weight applied %.3f, expected %.3f\n", static_cast<unsigned long long>(st.skipped),
                    static_cast<unsigned long long>(st.selected), applied, expected);
        CHECK(st.positions == positions && st.skipped > 0 && std::fabs(applied - expected) < 1e-3 * expected);
        Access::set_applied(m, {});
        m.set_mode(core::Mode::Exact, 0);
        delay_us = 0;
        right_again();

        // Injected errors, then a right pass.
        for (int round = 0; round < 6; ++round) {
            if (round % 2 == 0) {
                refuse = true;
                int code = 0;
                m.truncate(0);
                for (int at = 0; at + 8 <= kTokens && !code; at += 8)
                    code = error_code([&] { m.forward({&ref.tokens[static_cast<std::size_t>(at)], 8}, 0, {}); });
                refuse = false;
                CHECK(code == ENG_E_FILE);
            } else {
                m.truncate(0);
                m.forward({ref.tokens.data(), 4}, 0, {});
                m.set_keep_awake(false);           // its submissions would take the error
                dev->inject_submit_error(Err::OutOfDeviceMemory);
                CHECK(error_code([&] { m.forward({ref.tokens.data(), 4}, 0, {}); }) == ENG_E_GPU);
                m.set_keep_awake(true);
            }
            CHECK(error_code([&] { m.forward({ref.tokens.data(), 1}, 0, {}); }) == ENG_E_INVALID);
            CHECK(error_code([&] { m.truncate(1); }) == ENG_E_INVALID);
            right_again();
        }
    }
    fs::remove(file);
    return finish(*dev, args);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
