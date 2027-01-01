// Runs the reference and the GPU engine on the same tokens and compares every step.
//   gmodel_compare <first shard> <engram file> [--tokens n] [--batch n] [--layers a,b,c] [--isolate]
//                  [--f32-experts] [--special] [--act off|cache|full] [--skip-engram] [--vram-gb x] [--ram-gb x] <text>
// Chained: each engine follows its own results. --isolate: every layer of the GPU receives the stream
// of the reference. The reference takes about 10 s per token.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>

#include "../src/access.h"
#include "eng/model/transformer.h"
#include "eng/tok/tokenizer.h"
#include "rig.h"

using namespace eng;
using namespace eng::gmodel;
using Floats = std::vector<float>;

namespace {
const std::set<std::string> kSkip = {"attn_q", "attn_values", "compressed_latent", "compressed_kv", "index_k", "index_q", "selection", "selection_counts"};

struct Record {
    std::int64_t first;
    Floats data;
    std::size_t width;
};
double limit(const std::string& n) { return n == "attn_out" ? 5e-5 : 1e-5; }

std::vector<int> best(const float* l, std::size_t vocab) {
    std::vector<int> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int a, int b) { return l[a] > l[b]; });
    order.resize(5);
    return order;
}
std::vector<double> softmax(const float* l, std::size_t n) {
    const double top = *std::max_element(l, l + n);
    std::vector<double> p(n);
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += p[i] = std::exp(l[i] - top);
    for (double& v : p) v /= sum;
    return p;
}

int run(int argc, char** argv) {
    const vkt::Args args(argc, argv);
    if (args.rest.size() < 3) {
        std::fprintf(stderr, "usage: gmodel_compare <first shard> <engram file> [options] <text>\n");
        return 2;
    }
    const auto file = gguf::Model::open(args.rest[0], {}, std::filesystem::path(args.rest[1]));
    const tok::Tokenizer tokenizer(file.metadata());
    std::vector<std::int32_t> tokens = {tokenizer.bos()};
    std::string text = args.rest.back();             // @file: UTF-8, needed for the special tokens on Windows
    if (text.starts_with('@')) {
        std::ifstream in(text.substr(1), std::ios::binary);
        if (!in) throw std::runtime_error("cannot read " + text.substr(1));
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    for (std::int32_t t : tokenizer.encode(text, args.has("--special"))) tokens.push_back(t);
    if (args.has("--tokens")) tokens.resize(std::min(tokens.size(), static_cast<std::size_t>(std::stoul(args.value("--tokens")))));
    const std::size_t batch = std::clamp<std::size_t>(std::stoul(args.value("--batch", "8")), 1, 8);
    const bool isolate = args.has("--isolate");
    std::set<int> only;
    for (std::string s = args.value("--layers"); !s.empty();) {
        const auto comma = s.find(',');
        only.insert(std::stoi(s.substr(0, comma)));
        s = comma == std::string::npos ? "" : s.substr(comma + 1);
    }

    // ---- Reference ----
    std::map<std::pair<int, std::string>, std::vector<Record>> ref;
    std::map<std::pair<int, std::int64_t>, std::map<int, float>> routing;
    Floats ref_logits;
    std::size_t vocab = 0;
    // --reference <file>: keeps the slow part. Written when the file is missing, read otherwise.
    const std::filesystem::path kept = args.value("--reference");
    if (!kept.empty() && std::filesystem::exists(kept)) {
        std::ifstream in(kept, std::ios::binary);
        const auto number = [&] { std::uint64_t v = 0; in.read(reinterpret_cast<char*>(&v), 8); return static_cast<std::size_t>(v); };
        const auto floats = [&] { Floats v(number()); in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4)); return v; };
        if (number() != tokens.size()) throw std::runtime_error("the reference file is for another text");
        for (const auto t : tokens) if (number() != static_cast<std::size_t>(t)) throw std::runtime_error("the reference file is for another text");
        vocab = number(), ref_logits = floats();
        for (std::size_t n = number(); n; --n) {
            const int layer = static_cast<int>(number());
            std::string name(number(), '\0');
            in.read(name.data(), static_cast<std::streamsize>(name.size()));
            auto& list = ref[{layer, name}];
            for (std::size_t k = number(); k; --k) {
                Record x{static_cast<std::int64_t>(number()), {}, number()};
                x.data = floats(), list.push_back(std::move(x));
            }
        }
        for (std::size_t n = number(); n; --n) {
            const int layer = static_cast<int>(number());
            const auto pos = static_cast<std::int64_t>(number());
            auto& m = routing[{layer, pos}];
            for (std::size_t k = number(); k; --k) { const int e = static_cast<int>(number()); m[e] = 0; }
        }
        if (!in) throw std::runtime_error("the reference file is cut");
    } else {
        model::Options options;
        const std::string act = args.value("--act", "cache");          // activation rounding of the reference
        if (act == "off") options.act_quant = model::ActQuant::Off;
        else if (act == "full") options.act_quant = model::ActQuant::Full;
        else if (act != "cache") throw std::runtime_error("--act takes off, cache or full");
        options.skip_engram = args.has("--skip-engram");
        model::Transformer t(file, options);
        vocab = static_cast<std::size_t>(t.config().vocab);
        t.hooks().tensor = [&](const model::TensorEvent& e) {
            if (e.layer < 0 || kSkip.count(e.name)) return;
            std::size_t width = 1;
            for (std::size_t i = 1; i < e.shape.size(); ++i) width *= static_cast<std::size_t>(e.shape.begin()[i]);
            ref[{e.layer, e.name}].push_back({e.first_position, Floats(e.data, e.data + static_cast<std::size_t>(*e.shape.begin()) * width), width});
        };
        t.hooks().routing = [&](const model::RoutingEvent& e) {
            for (std::size_t i = 0; i < e.experts.size(); ++i) routing[{e.layer, e.first_position + static_cast<std::int64_t>(i) / e.per_position}][e.experts[i]] = e.weights[i];
        };
        auto state = t.new_state();
        for (std::size_t at = 0; at < tokens.size(); at += batch) {
            const auto start = std::chrono::steady_clock::now();
            const std::size_t n = std::min(batch, tokens.size() - at);
            const auto out = t.forward(state, {&tokens[at], n}, model::Logits::All);
            ref_logits.insert(ref_logits.end(), out.logits.begin(), out.logits.end());
            std::printf("reference: tokens %zu to %zu in %.1f s\n", at, at + n - 1, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            for (std::size_t i = at; i < at + n; ++i) {
                std::printf("  %zu [%s] then", i, tokenizer.bytes(tokens[i]).c_str());
                for (int x : best(&ref_logits[i * vocab], vocab)) std::printf(" [%s] %.2f", tokenizer.bytes(x).c_str(), ref_logits[i * vocab + static_cast<std::size_t>(x)]);
                std::printf("\n");
            }
        }
        if (!kept.empty()) {
            std::ofstream out(kept, std::ios::binary);
            const auto number = [&](std::size_t n) { const std::uint64_t v = n; out.write(reinterpret_cast<const char*>(&v), 8); };
            const auto floats = [&](const Floats& v) { number(v.size()); out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4)); };
            number(tokens.size());
            for (const auto x : tokens) number(static_cast<std::size_t>(x));
            number(vocab), floats(ref_logits), number(ref.size());
            for (const auto& [k, list] : ref) {
                number(static_cast<std::size_t>(k.first)), number(k.second.size());
                out.write(k.second.data(), static_cast<std::streamsize>(k.second.size()));
                number(list.size());
                for (const Record& x : list) number(static_cast<std::size_t>(x.first)), number(x.width), floats(x.data);
            }
            number(routing.size());
            for (const auto& [k, m] : routing) {
                number(static_cast<std::size_t>(k.first)), number(static_cast<std::size_t>(k.second)), number(m.size());
                for (const auto& e : m) number(static_cast<std::size_t>(e.first));
            }
            if (!out) throw std::runtime_error("cannot write the reference file");
        }
        if (args.has("--reference-only")) return 0;
    }
    const auto row = [&](int layer, const std::string& name, std::int64_t pos) -> std::pair<const float*, std::size_t> {
        const auto it = ref.find({layer, name});
        if (it == ref.end()) return {nullptr, 0};
        for (const Record& r : it->second)
            if (pos >= r.first && pos < r.first + static_cast<std::int64_t>(r.data.size() / r.width)) return {&r.data[static_cast<std::size_t>(pos - r.first) * r.width], r.width};
        return {nullptr, 0};
    };

    // ---- GPU ----
    vk::DeviceOptions device;
    device.vram_cap = 15ull << 30;
    auto dev = vkt::must(vk::Device::create(device), "device");
    RigOptions o;
    o.vram_experts = static_cast<std::uint64_t>(std::stod(args.value("--vram-gb", "4")) * 1e9);
    o.ram_experts = static_cast<std::uint64_t>(std::stod(args.value("--ram-gb", "12")) * 1e9);
    o.model.context_max = 4096;
    if (args.has("--f32-experts")) o.model.expert_act = vk::Act::F32;
    const auto start = std::chrono::steady_clock::now();
    Rig rig(*dev, file, o);
    rig.store.warm_up();
    std::printf("GPU engine loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    GpuModel& m = *rig.model;

    auto down = vkt::must(dev->buffer(512ull << 20, vk::Memory::Readback), "taps");
    struct Tapped { std::string name; int layer; std::uint64_t at; std::uint32_t n, width; };
    std::vector<Tapped> taps;
    std::uint64_t used = 0;
    m.set_tap([&](vk::Cmd& c, const gattn::TapEvent& e) {
        if (kSkip.count(e.name) || e.layer < 0) return;
        const std::uint64_t bytes = std::uint64_t{e.npos} * e.width * 4;
        c.copy(*e.buffer, e.offset, down, used, bytes);
        taps.push_back({e.name, e.layer, used, e.npos, e.width});
        used += bytes;
    });
    std::int64_t first = 0;
    const std::size_t stream = static_cast<std::size_t>(rig.cfg.hc) * static_cast<std::size_t>(rig.cfg.dim), hc = static_cast<std::size_t>(rig.cfg.hc);
    if (isolate)
        Access::set_inject(m, [&](int l, std::uint32_t n, float* s, float* pre) {
            if (l == 0) return false;
            for (std::uint32_t i = 0; i < n; ++i) {
                std::memcpy(s + i * stream, row(l - 1, "layer_out", first + i).first, stream * 4);
                std::memcpy(pre + i * hc, row(l - 1, "hc_ffn_pre", first + i).first, hc * 4);
            }
            return true;
        });
    std::size_t uses = 0, different = 0, on_gpu = 0;
    Access::set_applied(m, [&](const Applied& a) {
        for (int i = 0; i < 8; ++i) {
            if (!(a.mask >> i & 1)) continue;
            ++uses, on_gpu += a.on_gpu;
            different += !routing[{a.layer, first + i}].count(a.expert);
        }
    });

    struct Worst { double rel = 0, max = 0; };
    std::map<std::pair<int, std::string>, Worst> table;
    std::vector<std::pair<int, std::string>> order;
    Floats logits(tokens.size() * vocab);
    for (std::size_t at = 0; at < tokens.size(); at += batch) {
        const std::size_t n = std::min(batch, tokens.size() - at);
        taps.clear(), used = 0;
        first = static_cast<std::int64_t>(at);
        m.forward({&tokens[at], n}, static_cast<int>(n), {&logits[at * vocab], n * vocab});
        for (const Tapped& t : taps)
            for (std::uint32_t i = 0; i < t.n; ++i) {
                const auto [r, width] = row(t.layer, t.name, first + i);
                if (!r || width != t.width) { std::printf("no reference for %s\n", t.name.c_str()); continue; }
                const float* a = reinterpret_cast<const float*>(static_cast<const char*>(down.mapped()) + t.at) + std::size_t{i} * t.width;
                double d = 0, s = 0, top = 0;
                for (std::size_t k = 0; k < width; ++k) {
                    const double e = double(a[k]) - r[k];
                    d += e * e, s += double(r[k]) * r[k], top = std::max(top, std::fabs(e));
                }
                const std::pair key{t.layer, t.name};
                if (!table.count(key)) order.push_back(key);
                Worst& w = table[key];
                if (s > 0) w.rel = std::max(w.rel, std::sqrt(d / s)), w.max = std::max(w.max, top / std::sqrt(s / static_cast<double>(width)));
            }
    }
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::printf("\n%s, worst position\nlayer step              relative  maximum   limit\n", isolate ? "each layer fed with the reference" : "chained");
    for (const auto& k : order) {
        if (!only.empty() && !only.count(k.first)) continue;
        const Worst w = table[k];
        std::printf("%5d %-16s %9.1e %9.1e %9.0e%s\n", k.first, k.second.c_str(), w.rel, w.max, limit(k.second), w.rel > limit(k.second) ? "  over" : "");
    }
    for (const auto& k : order)
        if (table[k].rel > limit(k.second)) { std::printf("first step over its limit: layer %d, %s\n", k.first, k.second.c_str()); break; }
    std::printf("experts: %zu uses, %zu in VRAM, %zu not chosen by the reference\n", uses, on_gpu, different);

    std::size_t same = 0;
    double divergence = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const float *a = &logits[i * vocab], *r = &ref_logits[i * vocab];
        const auto x = best(a, vocab), y = best(r, vocab);
        const auto p = softmax(r, vocab), q = softmax(a, vocab);
        double kl = 0;
        for (std::size_t k = 0; k < vocab; ++k) if (p[k] > 0) kl += p[k] * std::log(p[k] / std::max(q[k], 1e-300));
        same += x[0] == y[0], divergence += kl;
        std::printf("after token %zu [%s]  KL %.2e\n  reference:", i, tokenizer.bytes(tokens[i]).c_str(), kl);
        for (int t : y) std::printf(" [%s] %.3f", tokenizer.bytes(t).c_str(), r[t]);
        std::printf("\n  GPU:      ");
        for (int t : x) std::printf(" [%s] %.3f", tokenizer.bytes(t).c_str(), a[t]);
        std::printf("\n");
    }
    std::printf("same first choice %zu of %zu, mean KL %.2e\n", same, tokens.size(), divergence / static_cast<double>(tokens.size()));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
