// draft_gguf IN.gguf LIKE.safetensors OUT.safetensors: a compressed DFlash 2 put back in BF16, under the names of the
// original, so that its guesses can be compared. LIKE: the original, for the names and the order.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "quant/quant.h"

namespace {
float half(const std::uint8_t* p) {
    const unsigned h = p[0] | p[1] << 8, e = h >> 10 & 31, m = h & 1023;
    const float v = e ? std::ldexp(1.0f + static_cast<float>(m) / 1024, static_cast<int>(e) - 15) : std::ldexp(static_cast<float>(m), -24);
    return h >> 15 ? -v : v;
}
// 256 values in 8 blocks of 32, 6-bit scales and lowest values.
void q4_k(const std::uint8_t* p, float* o) {
    const float d = half(p + 0), low = half(p + 2);
    const std::uint8_t *s = p + 4, *q = p + 16;
    for (int b = 0; b < 8; ++b) {
        int scale, least;
        if (b < 4) scale = s[b] & 63, least = s[b + 4] & 63;
        else scale = (s[b + 4] & 15) | (s[b - 4] >> 6) << 4, least = s[b + 4] >> 4 | (s[b] >> 6) << 4;
        const std::uint8_t* from = q + b / 2 * 32 + 0;
        for (int i = 0; i < 32; ++i) {
            const int at = b / 2 * 64 + b % 2 * 32 + i, n = b % 2 ? from[i] >> 4 : from[i] & 15;
            o[at] = d * static_cast<float>(scale * n) - low * static_cast<float>(least);
        }
    }
}
// 256 values in 16 blocks of 16: two low bits, one high bit apart, signed 6-bit scales.
void q3_k(const std::uint8_t* p, float* o) {
    const std::uint8_t *high = p, *q = p + 32, *s = p + 96;
    const float d = half(p + 108);
    for (int i = 0; i < 256; ++i) {
        const int b = i / 16, in = i % 128, byte = i / 128 * 32 + in % 32;
        const int two = q[byte] >> (in / 32 * 2) & 3, one = high[i % 32] >> (i / 32) & 1;
        const int l = b < 8 ? s[b] & 15 : s[b - 8] >> 4, h = s[8 + b % 4] >> (b / 4 * 2) & 3;
        o[i] = d * static_cast<float>((l | h << 4) - 32) * static_cast<float>(two - (one ? 0 : 4));
    }
}
// Name, type and place of the tensors of a GGUF; its types may be ones the engine does not run.
struct Tensor { std::uint32_t type = 0; std::uint64_t offset = 0; };
std::map<std::string, Tensor> tensors_of(std::ifstream& f) {
    const auto get = [&]<class T>(T) { T v{}; f.read(reinterpret_cast<char*>(&v), sizeof v); if (!f) throw std::runtime_error("header cut short"); return v; };
    const auto u32 = [&] { return get(std::uint32_t{}); };
    const auto u64 = [&] { return get(std::uint64_t{}); };
    const auto text = [&] { const auto n = u64(); if (n > (1u << 24)) throw std::runtime_error("header not understood"); std::string s(n, 0); f.read(s.data(), static_cast<std::streamsize>(n)); return s; };
    static constexpr int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (u32() != 0x46554747) throw std::runtime_error("not a GGUF");
    u32();
    const auto count = u64(), keys = u64();
    std::uint64_t align = 32;
    const auto skip = [&](std::uint32_t type, std::uint64_t n) {
        if (type > 12 || type == 9) throw std::runtime_error("header not understood");
        if (type == 8) for (std::uint64_t i = 0; i < n; ++i) text();
        else f.seekg(static_cast<std::streamoff>(n * static_cast<std::uint64_t>(sizes[type])), std::ios::cur);
    };
    for (std::uint64_t i = 0; i < keys; ++i) {
        const std::string key = text();
        const auto type = u32();
        if (key == "general.alignment") align = u32();
        else if (type == 9) { const auto of = u32(); const auto n = u64(); skip(of, n); }
        else skip(type, 1);
    }
    std::map<std::string, Tensor> out;
    for (std::uint64_t i = 0; i < count; ++i) {
        const std::string name = text();
        for (auto d = u32(); d--;) u64();
        Tensor t;
        t.type = u32(), t.offset = u64(), out[name] = t;
    }
    const auto base = (static_cast<std::uint64_t>(f.tellg()) + align - 1) / align * align;
    for (auto& [name, t] : out) t.offset += base;
    return out;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) return std::puts("draft_gguf IN.gguf LIKE.safetensors OUT.safetensors"), 2;
    std::ifstream like(argv[2], std::ios::binary), raw(argv[1], std::ios::binary);
    const auto model = tensors_of(raw);
    std::uint64_t n = 0;
    like.read(reinterpret_cast<char*>(&n), 8);
    std::string head(n, 0);
    like.read(head.data(), static_cast<std::streamsize>(n));
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(&n), 8), out.write(head.data(), static_cast<std::streamsize>(n));
    const auto name_of = [](std::string s) {               // the name in the GGUF of a tensor of the original
        if (s == "hidden_norm.weight") return std::string("enc.output_norm.weight");
        if (s == "norm.weight") return std::string("output_norm.weight");
        static const std::pair<const char*, const char*> parts[] = {{"candidate_selector.hidden_projection.", "selector_hidden."}, {"candidate_selector.predecessor_codebook", "selector_predecessor.weight"}, {"candidate_selector.successor_codebook", "selector_successor.weight"},
            {"attention_conv.base_kernel", "attn_conv_base"}, {"attention_conv.kernel_projection.", "attn_conv_proj."}, {"mlp_conv.base_kernel", "ffn_conv_base"}, {"mlp_conv.kernel_projection.", "ffn_conv_proj."}, {"layers.", "blk."}, {"self_attn.q_proj.", "attn_q."}, {"self_attn.k_proj.", "attn_k."}, {"self_attn.v_proj.", "attn_v."}, {"self_attn.o_proj.", "attn_output."},
            {"self_attn.q_norm.", "attn_q_norm."}, {"self_attn.k_norm.", "attn_k_norm."}, {"input_layernorm.", "attn_norm."}, {"post_attention_layernorm.", "ffn_norm."}, {"mlp.gate_proj.", "ffn_gate."}, {"mlp.up_proj.", "ffn_up."}, {"mlp.down_proj.", "ffn_down."}};
        for (const auto& [a, b] : parts) if (const auto at = s.find(a); at != s.npos) s.replace(at, std::strlen(a), b);
        return s;
    };
    for (std::size_t at = 0; (at = head.find("\"data_offsets\":[", at)) != std::string::npos; at += 16) {
        const auto open = head.rfind(":{", at), end = open - 1, begin = head.rfind('"', end - 1) + 1;
        const std::string name = head.substr(begin, end - begin);
        std::size_t used = 0;
        const std::uint64_t a = std::stoull(head.substr(at + 16), &used), b = std::stoull(head.substr(at + 17 + used)), count = (b - a) / 2;
        const auto& t = model.at(name_of(name));
        const auto of = static_cast<eng::quant::Type>(t.type);
        const std::uint64_t bytes = t.type == 12 ? count / 256 * 144 : t.type == 11 ? count / 256 * 110 : static_cast<std::uint64_t>(eng::quant::row_bytes(of, static_cast<std::int64_t>(count)));
        std::vector<std::uint8_t> in(bytes), was(b - a);
        raw.seekg(static_cast<std::streamoff>(t.offset)), raw.read(reinterpret_cast<char*>(in.data()), static_cast<std::streamsize>(in.size()));
        like.seekg(static_cast<std::streamoff>(8 + n + a)), like.read(reinterpret_cast<char*>(was.data()), static_cast<std::streamsize>(was.size()));
        if (!raw || !like) throw std::runtime_error("cannot read " + name);
        std::vector<float> v(count);
        const int type = static_cast<int>(t.type);
        if (type == 12 || type == 11) {                    // Q4_K, Q3_K
            const std::size_t each = type == 12 ? 144 : 110;
            for (std::size_t i = 0; i < count / 256; ++i) type == 12 ? q4_k(&in[i * each], &v[i * 256]) : q3_k(&in[i * each], &v[i * 256]);
        } else eng::quant::decode_row(of, in.data(), v.data(), static_cast<std::int64_t>(count));
        std::vector<std::uint16_t> w(count);
        double off = 0, all = 0;
        for (std::size_t i = 0; i < count; ++i) {
            std::uint32_t bits;
            std::memcpy(&bits, &v[i], 4);
            w[i] = static_cast<std::uint16_t>((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
            const std::uint32_t old = std::uint32_t{was[2 * i]} << 16 | std::uint32_t{was[2 * i + 1]} << 24;
            float x;
            std::memcpy(&x, &old, 4);
            off += (v[i] - x) * (v[i] - x), all += x * x;
        }
        out.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(w.size() * 2));
        std::printf("%-55s type %2d, error %.4f\n", name.c_str(), type, std::sqrt(off / all));
    }
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
