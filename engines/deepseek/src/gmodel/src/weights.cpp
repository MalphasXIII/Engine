#include "weights.h"

#include <algorithm>
#include <deque>
#include <string>
#include <unordered_map>

#include "eng/model/sources.h"
#include "vk/transfer.h"

namespace eng::gmodel {

namespace {

constexpr std::uint64_t kChunk = 1ull << 30, kPiece = 4ull << 20;
constexpr std::size_t kSlots = 12;

[[noreturn]] void fail(std::int32_t code, const std::string& m) { throw core::Error(code, m); }
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) fail(ENG_E_GPU, std::string(what) + ": " + s.msg);
}
vk::WType wtype(const gguf::Tensor& t) { return static_cast<vk::WType>(static_cast<std::uint32_t>(t.type)); }

struct Need {
    const gguf::Tensor* tensor;
    std::uint32_t buffer;
    std::uint64_t offset;
};

// Checks names, shapes and types, and gives every tensor a place.
struct Plan {
    const gguf::Model& file;
    const model::Config& cfg;
    std::vector<Need> needs;
    std::unordered_map<std::string, std::size_t> index;
    std::vector<std::uint64_t> sizes;             // of the buffers

    Plan(const gguf::Model& f, const model::Config& c) : file(f), cfg(c) {
        const std::int64_t dim = c.dim, hd = c.head_dim, hc = c.hc, mixes = (2 + hc) * hc, low = std::int64_t{c.o_groups} * c.o_rank;
        for (int l = 0; l < c.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char* s : {"hc_attn_", "hc_ffn_"}) {
                floats(p + s + "fn.weight", hc * dim, mixes);
                floats(p + s + "base.weight", mixes);
                floats(p + s + "scale.weight", 3);
            }
            floats(p + "attn_norm.weight", dim), floats(p + "ffn_norm.weight", dim);
            matrix(p + "attn_q_a.weight", dim, c.q_rank), floats(p + "attn_q_a_norm.weight", c.q_rank);
            matrix(p + "attn_q_b.weight", c.q_rank, c.n_heads * hd);
            matrix(p + "attn_kv.weight", dim, hd), floats(p + "attn_kv_a_norm.weight", hd);
            floats(p + "attn_sinks.weight", c.n_heads);
            matrix(p + "attn_output_a.weight", c.n_heads / c.o_groups * hd, low);
            matrix(p + "attn_output_b.weight", low, dim);
            if (c.is_kv_source(l)) {
                matrix(p + "attn_compressor_kv.weight", dim, hd);
                if (c.ratio[l] > 1) matrix(p + "attn_compressor_gate.weight", dim, hd);
                floats(p + "attn_compressor_norm.weight", hd);
                matrix(p + "indexer.attn_k.weight", hd, c.index_head_dim), floats(p + "indexer.k_norm.weight", c.index_head_dim);
            }
            if (c.is_index_source(l)) {
                matrix(p + "indexer.attn_q_b.weight", c.q_rank, std::int64_t{c.index_heads} * c.index_head_dim);
                matrix(p + "indexer.proj.weight", dim, c.index_heads);
            }
            if (c.engram_index(l) >= 0) {
                matrix(p + "engram_kv.weight", std::int64_t{c.engram.columns()} * c.engram.head_dim, (hc + 1) * dim);
                floats(p + "engram_gate.weight", dim, hc);
            }
            // exp_probs_b_vl.bias, the routing bias of image tokens, is not used.
            matrix(p + "ffn_gate_inp.weight", dim, c.n_experts), floats(p + "exp_probs_b.bias", c.n_experts);
            matrix(p + "ffn_gate_shexp.weight", dim, c.ffn_dim), matrix(p + "ffn_up_shexp.weight", dim, c.ffn_dim);
            matrix(p + "ffn_down_shexp.weight", c.ffn_dim, dim);
        }
        floats("output_norm.weight", dim);
        matrix("output.weight", dim, c.vocab);
    }

    const gguf::Tensor& shaped(const std::string& name, std::int64_t cols, std::int64_t rows) const {
        const gguf::Tensor* t = file.find(name);
        if (!t) fail(ENG_E_FILE, "tensor missing from the model: " + name);
        std::uint64_t count = 1;
        for (std::uint64_t d : t->dims) count *= d;
        if (t->dims.empty() || static_cast<std::int64_t>(t->dims[0]) != cols || count != static_cast<std::uint64_t>(cols * rows))
            fail(ENG_E_FILE, name + ": expected " + std::to_string(rows) + " rows of " + std::to_string(cols));
        return *t;
    }
    void place(const gguf::Tensor& t) {
        const std::uint64_t bytes = (t.size + 255) / 256 * 256;
        if (sizes.empty() || sizes.back() + bytes > kChunk) sizes.push_back(0);
        index[t.name] = needs.size();
        needs.push_back({&t, static_cast<std::uint32_t>(sizes.size() - 1), sizes.back()});
        sizes.back() += bytes;
    }
    void floats(const std::string& name, std::int64_t cols, std::int64_t rows = 1) {
        const gguf::Tensor& t = shaped(name, cols, rows);
        if (t.type != gguf::Type::F32) fail(ENG_E_FILE, name + ": F32 expected");
        place(t);
    }
    void matrix(const std::string& name, std::int64_t cols, std::int64_t rows) {
        const gguf::Tensor& t = shaped(name, cols, rows);
        const std::uint64_t row = vk::wtype_row_bytes(wtype(t), static_cast<std::uint64_t>(cols));
        if (!row || t.size != row * static_cast<std::uint64_t>(rows)) fail(ENG_E_FILE, name + ": weight type not supported on the GPU");
        place(t);
    }
    vk::WType expert(const std::string& name, std::int64_t cols, std::int64_t rows) const {
        const gguf::Tensor& t = shaped(name, cols, rows * cfg.n_experts);
        const std::uint64_t row = vk::wtype_row_bytes(wtype(t), static_cast<std::uint64_t>(cols));
        if (!row || row * static_cast<std::uint64_t>(rows) != t.expert_size) fail(ENG_E_FILE, name + ": weight type not supported on the GPU");
        return wtype(t);
    }
};

struct Pages {
    std::vector<std::byte> raw;
    std::byte* p;
    explicit Pages(std::size_t n) : raw(n + io::kAlign), p(raw.data() + (io::kAlign - reinterpret_cast<std::uintptr_t>(raw.data()) % io::kAlign) % io::kAlign) {}
};

struct Files {
    io::IoEngine& io;
    std::vector<io::FileId> ids;
    ~Files() {
        for (io::FileId f : ids) io.close_file(f);   // cancels and waits
    }
};

struct Piece {
    std::uint32_t file;
    std::uint64_t from, bytes;
    int buffer;                                   // -1: the embedding
    std::uint64_t to;
};

}  // namespace

std::uint64_t Weights::vram_bytes(const gguf::Model& file, const model::Config& cfg) {
    std::uint64_t n = 0;
    for (std::uint64_t s : Plan(file, cfg).sizes) n += s;
    return n;
}

Weights::Weights(vk::Device& device, io::IoEngine& io, const gguf::Model& file, const model::Config& cfg, const core::Progress& progress) {
    const Plan plan(file, cfg);
    for (std::uint64_t s : plan.sizes) {
        auto b = device.buffer(s, vk::Memory::Device, "shared weights");
        must(b.status(), "VRAM for the shared weights");
        buffers_.push_back(std::move(*b));
    }
    const gguf::Tensor& embed = plan.shaped("token_embd.weight", cfg.dim, cfg.vocab);
    embedding_type = model::quant_type(embed);
    embedding_row = embed.size / static_cast<std::uint64_t>(cfg.vocab);
    embedding.resize(embed.size);

    // ---- Reading ----
    std::vector<Piece> pieces;
    std::uint64_t total = 0, done = 0;
    const auto cut = [&](const gguf::Tensor& t, int buffer, std::uint64_t to) {
        total += t.size;
        for (std::uint64_t at = 0; at < t.size; at += kPiece) pieces.push_back({t.file, t.offset + at, std::min(kPiece, t.size - at), buffer, to + at});
    };
    for (const Need& n : plan.needs) cut(*n.tensor, static_cast<int>(n.buffer), n.offset);
    cut(embed, -1, 0);
    std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.file != b.file ? a.file < b.file : a.from < b.from; });

    const std::uint64_t capacity = io::slot_size(kPiece);
    Pages pages(capacity * kSlots);               // destroyed after `files`, which waits for the reads
    Files files{io, {}};
    std::vector<int> id(file.files().size(), -1);
    for (const Piece& p : pieces) {
        if (id[p.file] >= 0) continue;
        const auto r = io.open_file(file.files()[p.file].path);
        if (r.error) fail(ENG_E_FILE, "cannot open " + file.files()[p.file].path.string() + " (Windows error " + std::to_string(r.error) + ")");
        id[p.file] = static_cast<int>(files.ids.size());
        files.ids.push_back(r.id);
    }
    auto transfers = vk::Transfers::create(device, 4, kPiece * 2);
    must(transfers.status(), "staging memory");
    std::deque<std::pair<std::size_t, io::Group>> open;   // piece, read; the slot is piece % kSlots
    std::size_t next = 0;
    while (next < pieces.size() || !open.empty()) {
        while (next < pieces.size() && open.size() < kSlots) {
            const Piece& p = pieces[next];
            io::ReadDesc d;
            d.file = files.ids[static_cast<std::size_t>(id[p.file])], d.offset = p.from, d.size = p.bytes;
            d.dst = pages.p + next % kSlots * capacity, d.dst_capacity = capacity;
            open.emplace_back(next++, io.submit(d, io::Priority::demand));
        }
        const auto [which, group] = std::move(open.front());
        open.pop_front();
        group.wait();
        const Piece& p = pieces[which];
        const io::Result& r = group.result(0);
        if (!r.ok()) fail(ENG_E_FILE, "reading " + file.files()[p.file].path.string() + " failed (Windows error " + std::to_string(r.error) + ")");
        if (p.buffer < 0) std::copy_n(reinterpret_cast<const std::uint8_t*>(r.payload), p.bytes, embedding.data() + p.to);
        else must(transfers->upload(buffers_[static_cast<std::size_t>(p.buffer)], p.to, r.payload, p.bytes), "copying the shared weights");
        done += p.bytes;
        if (progress && !progress(done, total)) fail(ENG_E_CANCELLED, "loading cancelled");
    }
    auto last = transfers->flush();
    must(last.status(), "copying the shared weights");
    must(device.wait(*last), "copying the shared weights");

    // ---- Addresses ----
    const auto at = [&](const std::string& name) {
        const Need& n = plan.needs[plan.index.at(name)];
        return buffers_[n.buffer].address() + n.offset;
    };
    const auto mat = [&](const std::string& name) {
        const gguf::Tensor& t = *plan.needs[plan.index.at(name)].tensor;
        std::uint64_t rows = 1;
        for (std::size_t i = 1; i < t.dims.size(); ++i) rows *= t.dims[i];
        return gops::Matrix{at(name), wtype(t), static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(t.dims[0])};
    };
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gattn::LayerWeights a;
        a.q_a = mat(p + "attn_q_a.weight"), a.q_b = mat(p + "attn_q_b.weight"), a.kv = mat(p + "attn_kv.weight");
        a.o_a = mat(p + "attn_output_a.weight"), a.o_b = mat(p + "attn_output_b.weight");
        a.q_norm = at(p + "attn_q_a_norm.weight"), a.kv_norm = at(p + "attn_kv_a_norm.weight"), a.sink = at(p + "attn_sinks.weight");
        if (cfg.is_kv_source(l)) {
            a.comp_kv = mat(p + "attn_compressor_kv.weight"), a.index_k = mat(p + "indexer.attn_k.weight");
            if (cfg.ratio[l] > 1) a.comp_gate = mat(p + "attn_compressor_gate.weight");
            a.comp_norm = at(p + "attn_compressor_norm.weight"), a.index_k_norm = at(p + "indexer.k_norm.weight");
        }
        if (cfg.is_index_source(l)) a.index_q = mat(p + "indexer.attn_q_b.weight"), a.index_weight = mat(p + "indexer.proj.weight");
        attention.push_back(a);

        LayerParts y;
        const char* around[2] = {"hc_attn_", "hc_ffn_"};
        for (int s = 0; s < 2; ++s) y.mix[s] = {at(p + around[s] + "fn.weight"), at(p + around[s] + "scale.weight"), at(p + around[s] + "base.weight")};
        y.attn_norm = at(p + "attn_norm.weight"), y.ffn_norm = at(p + "ffn_norm.weight");
        if (cfg.engram_index(l) >= 0) y.engram_kv = mat(p + "engram_kv.weight"), y.engram_gate = at(p + "engram_gate.weight");
        y.gate = mat(p + "ffn_gate_inp.weight"), y.gate_bias = at(p + "exp_probs_b.bias");
        y.shared_gate = mat(p + "ffn_gate_shexp.weight"), y.shared_up = mat(p + "ffn_up_shexp.weight"), y.shared_down = mat(p + "ffn_down_shexp.weight");
        y.expert_gate = plan.expert(p + "ffn_gate_exps.weight", cfg.dim, cfg.ffn_dim);
        y.expert_up = plan.expert(p + "ffn_up_exps.weight", cfg.dim, cfg.ffn_dim);
        y.expert_down = plan.expert(p + "ffn_down_exps.weight", cfg.ffn_dim, cfg.dim);
        layers.push_back(y);
    }
    out_norm = at("output_norm.weight");
    head = mat("output.weight");
}

}  // namespace eng::gmodel
