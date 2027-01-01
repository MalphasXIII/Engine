#include "dflash.h"

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "eng/gops/stream_ops.h"
#include "quant/quant.h"
#include "shaders_embedded.h"
#include "vk/transfer.h"

namespace eng::nemo {
namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr u32 kDim = 3072, kHead = 128, kVocab = 262144, kGroups = 192, kSpare = 64;   // kSpare: positions of the ring over the window
constexpr u32 kMaxLayers = 5;
constexpr u64 kPage = 128ull << 20;

void must(const vk::Status& s) { if (!s.ok()) throw std::runtime_error(std::string("dflash: ") + vk::err_name(s.err) + " " + s.msg); }
template <class T>
T must(vk::Result<T> r) { must(r.status()); return std::move(*r); }

float bf16(const std::uint8_t* p) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    const u32 b = u32{h} << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
std::uint16_t half(float f) {                              // normal numbers and zero are enough here
    u32 b;
    std::memcpy(&b, &f, 4);
    const u32 sign = b >> 16 & 0x8000, mag = b & 0x7fffffff;
    if (mag < 0x38800000) return static_cast<std::uint16_t>(sign | static_cast<u32>(std::lround(std::fabs(f) * 0x1p24f)));
    return static_cast<std::uint16_t>(sign | ((mag - 0x38000000 + 0x1000) >> 13));
}
std::vector<std::uint8_t> to_q8(const std::vector<std::uint8_t>& w) {
    std::vector<std::uint8_t> out(w.size() / 64 * 34);
    for (std::size_t b = 0; b < w.size() / 64; ++b) {
        float x[32], top = 0;
        for (int i = 0; i < 32; ++i) x[i] = bf16(&w[b * 64 + static_cast<std::size_t>(i) * 2]), top = std::max(top, std::fabs(x[i]));
        const float d = top / 127, inv = d > 0 ? 1 / d : 0;
        const std::uint16_t h = half(d);
        std::uint8_t* o = &out[b * 34];
        std::memcpy(o, &h, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(std::clamp(std::lround(x[i] * inv), -127l, 127l)));
    }
    return out;
}

// The part of the safetensors format this file needs: a JSON object of flat entries, then the data.
class Tensors {
public:
    explicit Tensors(const std::filesystem::path& p) : in_(p, std::ios::binary) {
        u64 n = 0;
        if (!in_.read(reinterpret_cast<char*>(&n), 8) || n > (64u << 20)) throw std::runtime_error("cannot read " + p.string());
        head_.resize(n), start_ = 8 + n;
        in_.read(head_.data(), static_cast<std::streamsize>(n));
    }
    std::vector<std::uint8_t> bytes(const std::string& name, u64 elements) {
        const std::size_t at = head_.find("\"" + name + "\":"), end = head_.find('}', at);
        const std::string e = at == std::string::npos || end == std::string::npos ? "" : head_.substr(at, end - at);
        const std::size_t o = e.find("\"data_offsets\":[");
        if (o == std::string::npos || e.find("\"BF16\"") == std::string::npos) throw std::runtime_error("dflash: no BF16 tensor " + name);
        std::size_t used = 0;
        const u64 a = std::stoull(e.substr(o + 16), &used), b = std::stoull(e.substr(o + 17 + used));
        if (b - a != elements * 2) throw std::runtime_error("dflash: unexpected size of " + name);
        std::vector<std::uint8_t> v(b - a);
        in_.seekg(static_cast<std::streamoff>(start_ + a));
        if (!in_.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size()))) throw std::runtime_error("dflash: file cut short");
        return v;
    }

private:
    std::ifstream in_;
    std::string head_;
    u64 start_ = 0;
};
// The part of config.json that is needed: the first value of a key, wherever it is.
class Settings {
public:
    explicit Settings(const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        text_.assign(std::istreambuf_iterator<char>(in), {});
        std::erase_if(text_, [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; });
    }
    bool none() const { return text_.empty(); }
    std::string get(const std::string& key) const {        // "" when absent; a list without its brackets
        const std::string k = "\"" + key + "\":";
        std::size_t at = text_.find(k);
        if (at == std::string::npos) return "";
        at += k.size();
        if (text_[at] == '[') return text_.substr(at + 1, text_.find(']', at) - at - 1);
        return text_.substr(at, text_.find_first_of(",}", at) - at);
    }
    template <class T>
    void number(const std::string& key, T& to) const { if (const auto v = get(key); !v.empty() && v != "null") to = static_cast<T>(std::stod(v)); }
    std::vector<u32> list(const std::string& key) const {
        std::vector<u32> out;
        std::stringstream s(get(key));
        for (std::string x; std::getline(s, x, ',');) out.push_back(static_cast<u32>(std::stoul(x)));
        return out;
    }

private:
    std::string text_;
};
}  // namespace

DFlash::Shape DFlash::shape_of(const std::filesystem::path& weights) {
    Shape s;
    const Settings j(weights.parent_path() / "config.json");
    if (j.none()) return s;
    j.number("num_hidden_layers", s.layers), j.number("num_attention_heads", s.heads), j.number("num_key_value_heads", s.key_heads);
    j.number("intermediate_size", s.ffn), j.number("sliding_window", s.window), j.number("conv_kernel_size", s.conv), j.number("block_size", s.block);
    j.number("selector_top_k", s.choices), j.number("mask_token_id", s.mask), j.number("rms_norm_eps", s.eps), j.number("selector_unary_soft_cap", s.cap);
    s.causal = j.get("is_causal") == "true" || j.get("sliding_window_non_causal") == "false";
    s.anchor = j.get("sample_from_anchor") == "true";
    for (u32 l : j.list("no_rope_layers")) s.turned &= ~(1u << l);
    const auto fail = [&](const char* what) { throw std::runtime_error("dflash: " + weights.parent_path().string() + ": " + what); };
    std::vector<u32> t = j.list("aux_hidden_state_layer_ids");
    if (!t.empty()) s.raw = true, s.cut = 0.5f;                          // blocks, whose mixer input is read before its norm
    else if (t = j.list("target_layer_ids"); j.get("tap_mode") == "\"block_readout\"") for (u32& b : t) ++b;   // after block b = before the mixer of the next
    else                                                   // sublayers of the model, 72 in all
        for (u32& b : t) {
            static constexpr std::pair<u32, u32> known[] = {{5, 3}, {21, 12}, {39, 22}, {57, 32}, {72, kFinalTap}};
            const auto k = std::find_if(std::begin(known), std::end(known), [&](const auto& p) { return p.first == b; });
            if (k == std::end(known)) fail("unknown layers of the model");
            b = k->second;
        }
    if (t.size() != kFeatures) fail("5 layers of the model are expected");
    std::copy(t.begin(), t.end(), s.taps.begin());
    if (std::any_of(t.begin(), t.end(), [&](u32 b) { return b > kFinalTap || (b == kFinalTap && s.raw); })) fail("unknown layers of the model");
    if (s.layers < 1 || s.layers > kMaxLayers || s.heads % s.key_heads || s.block > kMaxRows || s.choices > kChoices || s.conv < 2 || s.conv > 4 || (s.causal && s.block > kRows && s.conv != 2)) fail("shape not handled");
    if (const auto m = weights.parent_path() / "mask_embedding.safetensors"; std::filesystem::exists(m)) {
        const auto w = Tensors(m).bytes("mask_embedding", kDim);
        for (u32 i = 0; i < kDim; ++i) s.mask_row.push_back(bf16(&w[2 * i]));
    }
    return s;
}

struct DFlash::Impl {
    const Shape z;
    const u32 ring, key_bytes;                             // positions; bytes of the keys of one position
    vk::Kernels& kernels;
    gops::DenseRunner& products;
    std::unique_ptr<gops::StreamOps> ops;
    vk::Pipeline rope, ring_put, score, sum, conv, add, swiglu;
    std::vector<vk::Buffer> pages;
    u64 used = 0;
    vk::Buffer memory;
    struct Layer {
        gops::Matrix q, k, v, o, gate, up, down, conv_a, conv_m;
        u64 norm = 0, mlp_norm = 0, q_norm = 0, k_norm = 0, base_a = 0, base_m = 0, keys = 0, values = 0;
    };
    std::vector<Layer> layers;
    gops::Matrix fc, projection;
    u64 context_norm = 0, norm = 0;
    u64 carry[4 * kMaxLayers] = {};                          // last row that went into each convolution
    u32 convolved = 0;
    bool more = false;
    u64 h = 0, u = 0, x = 0, extra = 0, q = 0, k = 0, v = 0, qr = 0, scores = 0, y = 0, gate = 0, up = 0, context = 0, ks[kMaxLayers] = {}, vs[kMaxLayers] = {};
    std::vector<std::uint8_t> before, after;               // BF16 [vocab][rank]

    Impl(const std::filesystem::path& file, const Shape& shape, vk::Kernels& kn, gops::DenseRunner& p, bool exact)
        : z(shape), ring(z.window + kSpare), key_bytes(z.key_heads * kHead * 2), kernels(kn), products(p), layers(z.layers) {
        vk::Device& dev = kn.device();
        gops::Shape s;
        s.dim = kDim, s.norm_eps = z.eps;
        ops = must(gops::StreamOps::create(kn, s));
        const auto make = [&](std::span<const u32> code, u32 push, const char* name, std::vector<std::pair<u32, u32>> c = {}) { return must(dev.pipeline({code, push, std::move(c), 64, name})); };
        const std::vector<std::pair<u32, u32>> heads{{0, z.heads}, {1, z.key_heads}, {2, z.window}, {3, ring}};
        rope = make(spirv_rope, 44, "rope"), ring_put = make(spirv_ring_put, 28, "ring_put"), score = make(spirv_window_score, 36, "window_score", heads);
        sum = make(spirv_window_sum, 36, "window_sum", heads), conv = make(spirv_group_conv, 44, "group_conv", {{0, z.conv}});
        add = make(spirv_small, 32, "small", {{0, 1}}), swiglu = make(spirv_small, 32, "small", {{0, 4}});

        Tensors t(file);
        vk::Transfers copy = must(vk::Transfers::create(dev, 4, 16ull << 20));
        const auto place = [&](const void* from, u64 n) {
            if (pages.empty() || used + n > pages.back().size()) pages.push_back(must(dev.buffer(std::max(n, kPage), vk::Memory::Device, "dflash"))), used = 0;
            must(copy.upload(pages.back(), used, from, n));
            const u64 at = pages.back().address() + used;
            used = std::min(pages.back().size(), (used + n + 255) & ~255ull);
            return at;
        };
        const auto matrix = [&](const std::string& name, u32 cols, u32 rows) {
            auto w = t.bytes(name + ".weight", u64{cols} * rows);
            if (!exact) w = to_q8(w);
            return gops::Matrix{place(w.data(), w.size()), exact ? vk::WType::BF16 : vk::WType::Q8_0, rows, cols};
        };
        const auto floats = [&](const std::string& name, u64 n) {
            const auto w = t.bytes(name, n);
            std::vector<float> f(n);
            for (u64 i = 0; i < n; ++i) f[i] = bf16(&w[2 * i]);
            return place(f.data(), n * 4);
        };
        fc = matrix("fc", kFeatures * kDim, kDim), projection = matrix("candidate_selector.hidden_projection", kDim, kRank);
        context_norm = floats("hidden_norm.weight", kDim), norm = floats("norm.weight", kDim);
        before = t.bytes("candidate_selector.predecessor_codebook", u64{kVocab} * kRank);
        after = t.bytes("candidate_selector.successor_codebook", u64{kVocab} * kRank);
        const u32 extra_ = 2 * z.conv * kGroups;
        for (u32 l = 0; l < z.layers; ++l) {
            const std::string p_ = "layers." + std::to_string(l) + ".";
            Layer& a = layers[l];
            a.q = matrix(p_ + "self_attn.q_proj", kDim, z.heads * kHead), a.k = matrix(p_ + "self_attn.k_proj", kDim, z.key_heads * kHead);
            a.v = matrix(p_ + "self_attn.v_proj", kDim, z.key_heads * kHead), a.o = matrix(p_ + "self_attn.o_proj", z.heads * kHead, kDim);
            a.gate = matrix(p_ + "mlp.gate_proj", kDim, z.ffn), a.up = matrix(p_ + "mlp.up_proj", kDim, z.ffn), a.down = matrix(p_ + "mlp.down_proj", z.ffn, kDim);
            a.conv_a = matrix(p_ + "attention_conv.kernel_projection", kDim, extra_), a.conv_m = matrix(p_ + "mlp_conv.kernel_projection", kDim, extra_);
            a.base_a = floats(p_ + "attention_conv.base_kernel", 2 * z.conv * kDim), a.base_m = floats(p_ + "mlp_conv.base_kernel", 2 * z.conv * kDim);
            a.norm = floats(p_ + "input_layernorm.weight", kDim), a.mlp_norm = floats(p_ + "post_attention_layernorm.weight", kDim);
            a.q_norm = floats(p_ + "self_attn.q_norm.weight", kHead), a.k_norm = floats(p_ + "self_attn.k_norm.weight", kHead);
        }
        must(dev.wait(must(copy.flush()), ~0ull));

        std::vector<std::pair<u64*, u64>> parts;
        u64 n = 0;
        const auto want = [&](u64& at, u64 bytes) { parts.push_back({&at, n}), n += (bytes + 255) & ~255ull; };
        const u32 b = z.causal ? kRows : std::max(kRows, z.block);
        for (u64* p2 : {&h, &u, &x, &y, &context}) want(*p2, u64{b} * kDim * 4);
        want(extra, u64{b} * extra_ * 4), want(q, u64{b} * z.heads * kHead * 4), want(qr, u64{b} * z.heads * kHead * 4), want(k, u64{b} * key_bytes * 2), want(v, u64{b} * key_bytes * 2);
        want(scores, u64{b} * z.heads * ring * 4), want(gate, u64{b} * z.ffn * 4), want(up, u64{b} * z.ffn * 4);
        for (u64& at : carry) want(at, kDim * 4);
        for (u32 l = 0; l < z.layers; ++l) want(ks[l], kReads * key_bytes * 2), want(vs[l], kReads * key_bytes * 2), want(layers[l].keys, u64{ring} * key_bytes), want(layers[l].values, u64{ring} * key_bytes);
        memory = must(dev.buffer(n, vk::Memory::Device, "dflash memory"));
        for (auto [at, off] : parts) *at = memory.address() + off;
    }

    using Step = gops::DenseRunner::Step;
    const vk::Act given = std::getenv("NEMO_DRAFT_EXACT") ? vk::Act::F32 : vk::Act::I8;   // rounded inputs, or exact ones to measure
    // A product reads 8 rows at most: more are cut in two.
    void mul(vk::Cmd& c, u32 n, std::span<const Step> s) {
        if (n <= 8) { must(products.record(c, given, n, s)); return; }
        if (n != 16) throw std::logic_error("dflash: 1 to 8 rows, or 16");
        std::vector<Step> halves;
        for (Step t : s) halves.push_back(t), t.x += u64{8} * t.w.cols * 4, t.y += u64{8} * t.w.rows * 4, halves.push_back(t);
        must(products.record(c, given, 8, halves));
    }
    void mul(vk::Cmd& c, u32 n, std::initializer_list<Step> s) { mul(c, n, std::span(s.begin(), s.size())); }
    void rotate(vk::Cmd& c, u64 from, u64 scale, u64 to, u32 heads, u32 first, u32 n, u32 ring_, bool turned) {
        const struct { u64 x, scale, o; u32 heads, first, ring; float eps, theta; } p{from, scale, to, heads, first, ring_, z.eps, turned ? 10000.0f : 0.0f};
        c.dispatch(rope, &p, 44, heads * n);
    }
    void put(vk::Cmd& c, u64 from, u64 to, u32 first, u32 n) {
        const struct { u64 x, o; u32 first, ring, width; } p{from, to, first, ring, z.key_heads * kHead};
        c.dispatch(ring_put, &p, 28, (z.key_heads * kHead + 255) / 256, n);
    }
    void element(vk::Cmd& c, const vk::Pipeline& op, u64 a, u64 b, u64 o, u32 count) {
        const struct { u64 a, b, o; u32 count, dim; } p{a, b, o, count, 0};
        c.dispatch(op, &p, 32, (count + 63) / 64);
        c.barrier();
    }
    void convolve(vk::Cmd& c, u64 from, u64 base, u32 side, u32 n, u64 to) {
        const u64 kept = carry[convolved++];
        const struct { u64 x, base, extra, o, before; u32 side; } p{from, base, extra, to, more ? kept : 0, side};
        c.dispatch(conv, &p, 44, kDim / 256, n);
        c.barrier();
        if (z.causal && n == kRows) c.copy(memory, from - memory.address() + u64{n - 1} * kDim * 4, memory, kept - memory.address(), kDim * 4);
    }
};

DFlash::DFlash(const std::filesystem::path& file, const Shape& shape, vk::Kernels& kernels, gops::DenseRunner& products, bool exact)
    : impl_(std::make_unique<Impl>(file, shape, kernels, products, exact)) {}
DFlash::~DFlash() = default;

void DFlash::read(vk::Cmd& c, std::uint64_t features, std::uint32_t first, std::uint32_t n) {
    Impl& d = *impl_;
    d.mul(c, n, {{d.fc, features, d.y}});
    must(d.ops->rms_norm(c, d.y, d.context_norm, kDim, n, d.context));
    std::vector<Impl::Step> s;
    for (u32 l = 0; l < d.z.layers; ++l) s.push_back({d.layers[l].k, d.context, d.ks[l]}), s.push_back({d.layers[l].v, d.context, d.vs[l]});
    d.mul(c, n, s);
    for (u32 l = 0; l < d.z.layers; ++l) d.rotate(c, d.ks[l], d.layers[l].k_norm, d.layers[l].keys, d.z.key_heads, first, n, d.ring, d.z.turned >> l & 1), d.put(c, d.vs[l], d.layers[l].values, first, n);
    c.barrier();
}

std::uint64_t DFlash::block(vk::Cmd& c, std::uint64_t embeddings, std::uint32_t at, std::uint32_t n, std::uint64_t projected, bool more) {
    Impl& d = *impl_;
    if (d.z.causal ? n > kRows : n != d.z.block || more) throw std::logic_error("dflash: rows of a block");
    d.convolved = 0, d.more = more;
    const u32 last = d.z.causal ? 0 : at + n - 1, heads = d.z.heads;
    u64 in = embeddings;
    for (const Impl::Layer& a : d.layers) {
        const bool turned = d.z.turned >> (&a - d.layers.data()) & 1;
        must(d.ops->rms_norm(c, in, a.norm, kDim, n, d.u));
        d.mul(c, n, {{a.conv_a, d.u, d.extra}});
        d.convolve(c, d.u, a.base_a, 0, n, d.x);
        d.mul(c, n, {{a.q, d.x, d.q}, {a.k, d.x, d.k}, {a.v, d.x, d.v}});
        d.rotate(c, d.q, a.q_norm, d.qr, heads, at, n, 0, turned);
        d.rotate(c, d.k, a.k_norm, a.keys, d.z.key_heads, at, n, d.ring, turned);
        d.put(c, d.v, a.values, at, n);
        c.barrier();
        const struct { u64 q, keys, o; u32 first, ring, last; } p{d.qr, a.keys, d.scores, at, d.ring, last};
        c.dispatch(d.score, &p, 36, (std::min(at + n, d.z.window + (last ? n : 0)) + 63) / 64, n * heads);
        c.barrier();
        const struct { u64 s, values, o; u32 first, ring, last; } r{d.scores, a.values, d.q, at, d.ring, last};
        c.dispatch(d.sum, &r, 36, n * heads);
        c.barrier();
        d.mul(c, n, {{a.o, d.q, d.y}});
        d.convolve(c, d.y, a.base_a, 1, n, d.x);
        d.element(c, d.add, in, d.x, d.h, n * kDim);
        in = d.h;
        must(d.ops->rms_norm(c, d.h, a.mlp_norm, kDim, n, d.u));
        d.mul(c, n, {{a.conv_m, d.u, d.extra}});
        d.convolve(c, d.u, a.base_m, 0, n, d.x);
        d.mul(c, n, {{a.gate, d.x, d.gate}, {a.up, d.x, d.up}});
        d.element(c, d.swiglu, d.gate, d.up, d.gate, n * d.z.ffn);
        d.mul(c, n, {{a.down, d.gate, d.y}});
        d.convolve(c, d.y, a.base_m, 1, n, d.x);
        d.element(c, d.add, d.h, d.x, d.h, n * kDim);
    }
    must(d.ops->rms_norm(c, d.h, d.norm, kDim, n, d.u));
    d.mul(c, n, {{d.projection, d.u, projected}});
    return d.u;
}

const DFlash::Shape& DFlash::shape() const { return impl_->z; }
std::uint64_t DFlash::bytes() const {
    u64 n = impl_->memory.size();
    for (const auto& p : impl_->pages) n += p.size();
    return n;
}
vk::Buffer& DFlash::memory() { return impl_->memory; }
std::vector<std::pair<std::uint64_t, std::uint64_t>> DFlash::remembered() const {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    for (const auto& a : impl_->layers)
        for (u64 at : {a.keys, a.values}) out.push_back({at - impl_->memory.address(), u64{impl_->ring} * impl_->key_bytes});
    return out;
}
void DFlash::rescore(std::int32_t before, const float* projected, std::span<const std::int32_t> tokens, float* logits) const {
    float c[kRank];
    const std::uint8_t* b = &impl_->before[static_cast<std::size_t>(before) * kRank * 2];
    for (u32 i = 0; i < kRank; ++i) c[i] = bf16(b + 2 * i) * projected[i];
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::uint8_t* a = &impl_->after[static_cast<std::size_t>(tokens[t]) * kRank * 2];
        float s = 0;
        for (u32 i = 0; i < kRank; ++i) s += c[i] * bf16(a + 2 * i);
        logits[t] += s;
    }
}

}  // namespace eng::nemo
