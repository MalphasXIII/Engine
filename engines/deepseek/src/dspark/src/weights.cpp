#include "weights.h"

#include <windows.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#include "eng/par/pool.h"
#include "quant/quant.h"
#include "vk/transfer.h"

namespace eng::dspark {

void fail(std::int32_t code, const std::string& m) { throw core::Error(code, "draft model: " + m); }
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) fail(ENG_E_GPU, std::string(what) + ": " + s.msg);
}

Pages::Pages(std::uint64_t bytes) : p_(static_cast<std::byte*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))) {
    if (!p_) fail(ENG_E_MEMORY, "not enough RAM for the experts");
}
Pages::~Pages() {
    if (p_) VirtualFree(p_, 0, MEM_RELEASE);
}

namespace {
constexpr std::uint64_t kChunk = 1ull << 30, kPiece = 32ull << 20;

// How a tensor is kept in VRAM.
enum class Keep { F32, Bf16, Q8 };
struct Need {
    const gguf::Tensor* tensor;
    Keep keep;
    std::uint32_t buffer = 0;
    std::uint64_t offset = 0, bytes = 0;
};

std::uint64_t kept_bytes(const gguf::Tensor& t, Keep k) {
    std::uint64_t n = 1;
    for (std::uint64_t d : t.dims) n *= d;
    return k == Keep::F32 ? n * 4 : k == Keep::Bf16 ? n * 2 : n / 32 * 34;
}

struct Plan {
    const gguf::Model& file;
    std::vector<Need> needs;
    std::unordered_map<std::string, std::size_t> index;
    std::vector<std::uint64_t> sizes;

    const gguf::Tensor& shaped(const std::string& name, std::uint64_t cols, std::uint64_t rows, gguf::Type type) const {
        const gguf::Tensor* t = file.find(name);
        if (!t) fail(ENG_E_FILE, "tensor missing: " + name);
        std::uint64_t n = 1;
        for (std::uint64_t d : t->dims) n *= d;
        if (t->dims.empty() || t->dims[0] != cols || n != cols * rows) fail(ENG_E_FILE, name + ": expected " + std::to_string(rows) + " rows of " + std::to_string(cols));
        if (t->type != type) fail(ENG_E_FILE, name + ": unexpected weight type");
        return *t;
    }
    void place(const gguf::Tensor& t, Keep keep) {
        const std::uint64_t bytes = kept_bytes(t, keep), padded = (bytes + 255) / 256 * 256;
        if (sizes.empty() || sizes.back() + padded > kChunk) sizes.push_back(0);
        index[t.name] = needs.size();
        needs.push_back({&t, keep, static_cast<std::uint32_t>(sizes.size() - 1), sizes.back(), bytes});
        sizes.back() += padded;
    }
    std::uint64_t vocab() const {
        const gguf::Tensor* t = file.find("markov_w1.weight");
        return t && t->dims.size() == 2 ? t->dims[1] : 0;
    }

    Plan(const gguf::Model& f, bool compact) : file(f) {
        if (f.arch() != "dflash") fail(ENG_E_FILE, "this file is not a DSpark model (architecture " + f.arch() + ")");
        const auto expect = [&](const char* key, double want) {
            double got = std::numeric_limits<double>::quiet_NaN();
            const gguf::Value& v = f.hparam(key);
            got = v.type == gguf::ValueType::F32 || v.type == gguf::ValueType::F64 ? v.as_float() : static_cast<double>(v.as_uint());
            if (std::fabs(got - want) > 1e-6 * std::fabs(want)) fail(ENG_E_FILE, std::string(key) + " is " + std::to_string(got) + ", " + std::to_string(want) + " expected");
        };
        try {
            expect("block_count", kLayers), expect("embedding_length", kDim), expect("feed_forward_length", kFfn);
            expect("attention.head_count", kHeads), expect("attention.key_length", kWidth), expect("rope.dimension_count", 64), expect("rope.freq_base", 10000);
            expect("attention.q_lora_rank", kRank), expect("attention.sliding_window", kWindow), expect("expert_count", kExperts), expect("expert_used_count", kActive);
            expect("expert_weights_scale", 1.5), expect("attention.output_group_count", 8), expect("attention.output_lora_rank", kLow / 8);
            expect("hyper_connection.count", kHc), expect("hyper_connection.sinkhorn_iterations", 20), expect("block_size", kBlock);
        } catch (const core::Error&) {
            throw;
        } catch (const std::exception& e) {
            fail(ENG_E_FILE, e.what());
        }
        using T = gguf::Type;
        const Keep large = compact ? Keep::Q8 : Keep::Bf16;
        const auto floats = [&](const std::string& n, std::uint64_t cols, std::uint64_t rows = 1) { place(shaped(n, cols, rows, T::F32), Keep::F32); };
        const auto matrix = [&](const std::string& n, std::uint64_t cols, std::uint64_t rows) { place(shaped(n, cols, rows, T::BF16), large); };
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char* s : {"hc_attn_", "hc_ffn_"}) floats(p + s + "fn.weight", kHc * kDim, 24), floats(p + s + "base.weight", 24), floats(p + s + "scale.weight", 3);
            floats(p + "attn_norm.weight", kDim), floats(p + "ffn_norm.weight", kDim), floats(p + "attn_q_a_norm.weight", kRank);
            floats(p + "attn_kv_a_norm.weight", kWidth), floats(p + "attn_sinks.weight", kHeads);
            matrix(p + "attn_q_a.weight", kDim, kRank), matrix(p + "attn_q_b.weight", kRank, kHeads * kWidth), matrix(p + "attn_kv.weight", kDim, kWidth);
            matrix(p + "attn_output_a.weight", kHeads / 8 * kWidth, kLow), matrix(p + "attn_output_b.weight", kLow, kDim);
            matrix(p + "ffn_gate_shexp.weight", kDim, kFfn), matrix(p + "ffn_up_shexp.weight", kDim, kFfn), matrix(p + "ffn_down_shexp.weight", kFfn, kDim);
            place(shaped(p + "ffn_gate_inp.weight", kDim, kExperts, T::F32), Keep::Bf16);
            shaped(p + "exp_probs_b.bias", kExperts, 1, T::F32);
            shaped(p + "ffn_gate_exps.weight", kDim, kFfn * kExperts, T::MXFP4), shaped(p + "ffn_up_exps.weight", kDim, kFfn * kExperts, T::MXFP4);
            shaped(p + "ffn_down_exps.weight", kFfn, kDim * kExperts, T::MXFP4);
        }
        matrix("fc.weight", 3 * kDim, kDim);
        floats("enc.output_norm.weight", kDim), floats("output_norm.weight", kDim);
        shaped("conf_proj.weight", kDim + kMarkov, 1, T::F32);
        if (!vocab()) fail(ENG_E_FILE, "tensor missing: markov_w1.weight");
        shaped("markov_w1.weight", kMarkov, vocab(), T::BF16);
        place(shaped("markov_w2.weight", kMarkov, vocab(), T::BF16), Keep::Bf16);
    }
};

const char* const kExpertParts[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

// Nearest binary16, ties to even, of a finite positive number below 65504.
std::uint16_t to_half(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    const int e = static_cast<int>(u >> 23) - 127 + 15;
    if (e >= 31) return 0x7bff;
    if (e <= -11) return 0;
    std::uint32_t m = (u & 0x7fffff) | 0x800000;
    const int shift = e > 0 ? 13 : 14 - e;
    const std::uint32_t half = 1u << (shift - 1), rest = m & ((1u << shift) - 1);
    m >>= shift;
    if (rest > half || (rest == half && (m & 1))) ++m;
    return static_cast<std::uint16_t>(e > 0 ? m + (static_cast<std::uint32_t>(e - 1) << 10) : m);
}

// Blocks of 32: scale (binary16), then 32 signed bytes. Returns the sums of squares of error and values.
std::pair<double, double> to_q8(const std::uint16_t* bf16, std::uint64_t n, std::uint8_t* out) {
    double error = 0, sum = 0;
    for (std::uint64_t b = 0; b < n; b += 32, out += 34) {
        float x[32], most = 0;
        for (int i = 0; i < 32; ++i) x[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bf16[b + static_cast<std::uint64_t>(i)]) << 16), most = std::max(most, std::fabs(x[i]));
        const std::uint16_t h = to_half(most / 127);
        const float d = quant::half_to_float(h), inv = d > 0 ? 1 / d : 0;
        std::memcpy(out, &h, 2);
        float e = 0, s = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = std::clamp(static_cast<int>(std::lrintf(x[i] * inv)), -127, 127);
            out[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            const float r = x[i] - d * static_cast<float>(q);
            e += r * r, s += x[i] * x[i];
        }
        error += e, sum += s;
    }
    return {error, sum};
}

}  // namespace

std::uint64_t Weights::vram_bytes(const gguf::Model& file, bool compact) {
    std::uint64_t n = 0;
    for (std::uint64_t s : Plan(file, compact).sizes) n += s;
    return n;
}
std::uint64_t Weights::ram_bytes(const gguf::Model& file) {
    std::uint64_t n = file.at("markov_w1.weight").size;
    for (int l = 0; l < kLayers; ++l)
        for (const char* part : kExpertParts) n += io::slot_size(file.at("blk." + std::to_string(l) + "." + part).size);
    return n;
}

Weights::Weights(vk::Device& device, io::IoEngine& io, par::Pool& pool, const gguf::Model& file, std::int64_t vocab, bool compact, const core::Progress& progress) {
    const Plan plan(file, compact);
    if (plan.vocab() != static_cast<std::uint64_t>(vocab)) fail(ENG_E_FILE, "its vocabulary is not that of the model");
    const gguf::Value* token = file.metadata().find("tokenizer.ggml.mask_token_id");
    if (!token) fail(ENG_E_FILE, "no mask token");
    mask = static_cast<core::Token>(token->as_uint());
    if (mask < 0 || mask >= vocab) fail(ENG_E_FILE, "bad mask token");

    for (std::uint64_t s : plan.sizes) buffers_.push_back(must(device.buffer(s, vk::Memory::Device, "draft weights"), "VRAM for the weights"));
    std::uint64_t total = 0, done = 0;
    for (const gguf::Tensor& t : file.tensors()) total += t.size;
    const auto step = [&](std::uint64_t bytes) {
        done += bytes;
        if (progress && !progress(done, total)) fail(ENG_E_CANCELLED, "loading cancelled");
    };

    struct Opened {
        io::IoEngine& io;
        io::OpenResult r;
        ~Opened() { io.close_file(r.id); }        // cancels and waits
    } opened{io, io.open_file(file.files()[0].path)};
    if (opened.r.error) fail(ENG_E_FILE, "cannot open " + file.files()[0].path.string() + " (Windows error " + std::to_string(opened.r.error) + ")");
    // Reads a range into `to`, which holds slot_size(bytes) bytes. Returns where it starts.
    const auto read = [&](std::uint64_t offset, std::uint64_t bytes, std::byte* to) {
        const std::uint64_t first = io::align_down(offset), last = offset + bytes;
        std::vector<io::ReadDesc> parts;
        for (std::uint64_t at = first; at < last; at += kPiece) {
            io::ReadDesc d;
            d.file = opened.r.id, d.offset = at, d.size = std::min(kPiece, last - at), d.dst = to + (at - first), d.dst_capacity = io::envelope_size(at, d.size);
            parts.push_back(d);
        }
        const io::Group g = io.submit(parts, io::Priority::demand);
        for (std::uint32_t i = 0; i < parts.size(); ++i) {
            g.wait(i, io::kForever);
            if (!g.result(i).ok()) fail(ENG_E_FILE, "reading " + file.files()[0].path.string() + " failed (Windows error " + std::to_string(g.result(i).error) + ")");
        }
        return to + (offset - first);
    };
    const auto values = [&](const std::string& name) {
        const gguf::Tensor& t = file.at(name);
        const Pages p(io::slot_size(t.size));
        std::vector<float> v(t.size / 4);
        std::memcpy(v.data(), read(t.offset, t.size, p.data()), t.size);
        step(t.size);
        return v;
    };

    // ---- VRAM ----
    std::uint64_t largest = 0;
    for (const Need& n : plan.needs) largest = std::max(largest, n.tensor->size);
    {
        const Pages raw(io::slot_size(largest));
        std::vector<std::uint8_t> converted;
        auto transfers = vk::Transfers::create(device, 4, 8ull << 20);
        must(transfers.status(), "staging memory");
        for (const Need& n : plan.needs) {
            const std::byte* from = read(n.tensor->offset, n.tensor->size, raw.data());
            const void* use = from;
            if (n.keep == Keep::Bf16 && n.tensor->type == gguf::Type::F32) {
                // The router: every value of the file is an exact BF16.
                converted.resize(n.bytes);
                for (std::uint64_t i = 0; i < n.bytes / 2; ++i) {
                    std::uint16_t half[2];
                    std::memcpy(half, from + 4 * i, 4);
                    if (half[0]) fail(ENG_E_FILE, n.tensor->name + ": more precise than BF16");
                    std::memcpy(converted.data() + 2 * i, &half[1], 2);
                }
                use = converted.data();
            } else if (n.keep == Keep::Q8) {
                converted.resize(n.bytes);
                const std::uint64_t cols = n.tensor->dims[0], rows = n.tensor->size / 2 / cols;
                std::vector<double> worst(static_cast<std::size_t>(pool.size()), 0.0);
                const std::uint16_t* source = reinterpret_cast<const std::uint16_t*>(from);
                pool.for_each(static_cast<std::int64_t>(rows), [&](std::int64_t r, int worker) {
                    const auto [e, s] = to_q8(source + static_cast<std::uint64_t>(r) * cols, cols, converted.data() + static_cast<std::uint64_t>(r) * (cols / 32 * 34));
                    if (s > 0) worst[static_cast<std::size_t>(worker)] = std::max(worst[static_cast<std::size_t>(worker)], std::sqrt(e / s));
                }, 16);
                for (double w : worst) conversion_error = std::max(conversion_error, w);
                use = converted.data();
            }
            for (std::uint64_t at = 0; at < n.bytes; at += 4ull << 20)
                must(transfers->upload(buffers_[n.buffer], n.offset + at, static_cast<const std::byte*>(use) + at, std::min(4ull << 20, n.bytes - at)), "copying the weights");
            step(n.tensor->size);
        }
        const vk::Ticket last = must(transfers->flush(), "copying the weights");
        must(device.wait(last), "copying the weights");
    }
    const auto at = [&](const std::string& name) {
        const Need& n = plan.needs[plan.index.at(name)];
        return buffers_[n.buffer].address() + n.offset;
    };
    const auto mat = [&](const std::string& name) {
        const Need& n = plan.needs[plan.index.at(name)];
        const std::uint64_t cols = n.tensor->dims[0], rows = kept_bytes(*n.tensor, Keep::F32) / 4 / cols;
        return gops::Matrix{at(name), n.keep == Keep::Q8 ? vk::WType::Q8_0 : vk::WType::BF16, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols)};
    };

    // ---- RAM ----
    experts_.reserve(3 * kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& y = layers[l];
        const char* around[2] = {"hc_attn_", "hc_ffn_"};
        for (int s = 0; s < 2; ++s) y.mix[s] = {at(p + around[s] + "fn.weight"), at(p + around[s] + "scale.weight"), at(p + around[s] + "base.weight")};
        y.attn_norm = at(p + "attn_norm.weight"), y.ffn_norm = at(p + "ffn_norm.weight"), y.q_norm = at(p + "attn_q_a_norm.weight");
        y.kv_norm = at(p + "attn_kv_a_norm.weight"), y.sink = at(p + "attn_sinks.weight");
        y.q_a = mat(p + "attn_q_a.weight"), y.q_b = mat(p + "attn_q_b.weight"), y.kv = mat(p + "attn_kv.weight");
        y.o_a = mat(p + "attn_output_a.weight"), y.o_b = mat(p + "attn_output_b.weight"), y.gate = mat(p + "ffn_gate_inp.weight");
        y.shared_gate = mat(p + "ffn_gate_shexp.weight"), y.shared_up = mat(p + "ffn_up_shexp.weight"), y.shared_down = mat(p + "ffn_down_shexp.weight");
        y.gate_bias = values(p + "exp_probs_b.bias");
        model::WeightSlice* slices[3] = {&y.gate_experts, &y.up_experts, &y.down_experts};
        for (int k = 0; k < 3; ++k) {
            const gguf::Tensor& t = file.at(p + kExpertParts[k]);
            experts_.emplace_back(io::slot_size(t.size));
            *slices[k] = {quant::Type::MXFP4, reinterpret_cast<const std::uint8_t*>(read(t.offset, t.size, experts_.back().data()))};
            expert_bytes[k] = t.size / kExperts;
            step(t.size);
        }
    }
    join = mat("fc.weight"), markov_out = mat("markov_w2.weight");
    join_norm = at("enc.output_norm.weight"), out_norm = at("output_norm.weight");
    confidence = values("conf_proj.weight");
    const gguf::Tensor& w1 = file.at("markov_w1.weight");
    const Pages p(io::slot_size(w1.size));
    markov_in.resize(w1.size);
    std::memcpy(markov_in.data(), read(w1.offset, w1.size, p.data()), w1.size);
    step(w1.size);
}

}  // namespace eng::dspark
