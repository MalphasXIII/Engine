#include "eng/gattn/attention.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "internal.h"

namespace eng::gattn {

namespace {
constexpr std::uint32_t kHeads = 64, kWidth = 512, kRope = 64, kIndexHeads = 32, kIndexWidth = 128;
constexpr std::uint32_t kRing = 160, kRawRing = 32, kFrames = 2, kBatch = vk::kMaxBatch;
constexpr std::uint64_t kRopeRow = kRope * 4;

struct SmallPush {
    std::uint64_t a, b, o;
    std::uint32_t width, first, rows, n;
};
struct ScorePush {
    std::uint64_t keys, q, w, o, blocks, block_counts;
    std::uint32_t n, stride, first, ratio, npos, block_size;
    float scale;
};
struct BlockPush {
    std::uint64_t scores, o;
    std::uint32_t n, stride, out_stride, first, ratio, block_size;
};
constexpr std::uint32_t kSmallPush = 40, kScorePush = 76, kBlockPush = 40;

vk::Status bad(const char* m) { return {vk::Err::InvalidArgument, m}; }

// Byte offsets inside the scratch buffer.
struct Scratch {
    std::uint64_t qr, q, kv, value, gate, latent, key, iq, iw, packed_q, scores, blocks, ids, counts, cand, cand_counts, values, parts, low, bytes;
    std::uint32_t groups_max, blocks_max;

    Scratch(const model::Config& c, std::uint32_t context_max) {
        std::uint64_t at = 0;
        const auto take = [&](std::uint64_t bytes) {
            const std::uint64_t r = at;
            at += (bytes + 255) / 256 * 256;
            return r;
        };
        groups_max = 0;
        int smallest = 0;
        for (int l = 0; l < c.n_layers; ++l)
            if (c.ratio[l] > 0) smallest = smallest ? std::min(smallest, c.ratio[l]) : c.ratio[l];
        if (smallest) groups_max = context_max / static_cast<std::uint32_t>(smallest);
        groups_max = (groups_max + 1023) / 1024 * 1024;
        blocks_max = c.candidate_block_size ? (groups_max / static_cast<std::uint32_t>(c.candidate_block_size) + 1023) / 1024 * 1024 : 0;
        // The candidate groups of one position can exceed the groups of a short context by one block.
        qr = take(kBatch * 4ull * static_cast<std::uint64_t>(c.q_rank));
        q = take(kBatch * 4ull * kHeads * kWidth);
        kv = take(kBatch * 4ull * kWidth);
        value = take(kBatch * 4ull * kWidth);
        gate = take(kBatch * 4ull * kWidth);
        latent = take(kBatch * 4ull * kWidth);
        key = take(kBatch * 4ull * kIndexWidth);
        iq = take(kBatch * 4ull * kIndexHeads * kIndexWidth);
        iw = take(kBatch * 4ull * kIndexHeads);
        packed_q = take(std::uint64_t{kBatch} * kIndexHeads * kQueryBytes);
        scores = take(kBatch * 4ull * (groups_max + 1024));
        blocks = take(kBatch * 4ull * blocks_max);
        ids = take(kBatch * 4ull * kSelStride);
        counts = take(kBatch * 4ull);
        cand = take(kBatch * 4ull * kCandStride);
        cand_counts = take(kBatch * 4ull);
        values = take(kBatch * 4ull * kHeads * kWidth);
        parts = take(kBatch * 4ull * static_cast<std::uint64_t>(c.o_groups) * c.o_rank);
        low = take(kBatch * 4ull * static_cast<std::uint64_t>(c.o_groups) * c.o_rank);
        bytes = at;
    }
};

std::uint32_t source_groups(const model::Config& c, int l, std::uint32_t context_max) {
    return context_max / static_cast<std::uint32_t>(c.ratio[l]) + 1;
}
}  // namespace

struct Attention::Impl {
    vk::Kernels& kernels;
    gops::StreamOps& stream;
    gops::DenseRunner& dense;
    AttentionCore& core;
    model::Config cfg;
    std::vector<LayerWeights> layers;
    Options opt;
    Scratch at;

    vk::Pipeline quant[kRowKinds], store, pool, join, score, score_list, best;
    TopK topk;
    vk::Buffer scratch, rings;                    // rings: [layer][kRing][512]
    struct Source {
        vk::Buffer groups, keys, raw;             // raw: values then scores, [2][kRawRing][512]
    };
    std::vector<Source> sources;                  // per layer; empty unless a KV source
    vk::Buffer params;                            // [kFrames] : ranges, rope tables
    model::Rope window_rope, compress_rope;
    std::vector<int> ratios;                      // distinct ratios of the KV sources

    std::int64_t size = 0, longest = 0;
    std::uint32_t n = 0, frame = 0;
    int next_layer = 0;
    bool open = false, broken = false;
    Tap tap;

    Impl(vk::Kernels& k, gops::StreamOps& s, gops::DenseRunner& d, AttentionCore& co, const model::Config& c, std::vector<LayerWeights> w, const Options& o)
        : kernels(k), stream(s), dense(d), core(co), cfg(c), layers(std::move(w)), opt(o), at(c, o.context_max),
          window_rope(c.rope_dim, c.rope_base, 0, 1, 0, 0),
          compress_rope(c.rope_dim, c.compress_rope_base, c.yarn_original_ctx, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow) {
        for (int l = 0; l < cfg.n_layers; ++l)
            if (cfg.ratio[l] > 0 && cfg.is_kv_source(l) && std::find(ratios.begin(), ratios.end(), cfg.ratio[l]) == ratios.end())
                ratios.push_back(cfg.ratio[l]);
    }

    // ---- Per-pass parameters: ranges, window rope, compressed rope, then one table of group positions per ratio ----
    static constexpr std::uint64_t kRanges = 256, kTable = kBatch * kRopeRow;
    std::uint64_t frame_bytes() const { return kRanges + (2 + ratios.size()) * kTable; }
    std::uint64_t param(std::uint64_t offset) const { return params.address() + frame * frame_bytes() + offset; }
    std::uint64_t query_rope(int l) const { return param(kRanges + (cfg.ratio[l] > 0 ? kTable : 0)); }
    std::uint64_t group_rope(int l) const {
        const auto r = std::find(ratios.begin(), ratios.end(), cfg.ratio[l]) - ratios.begin();
        return param(kRanges + (2 + static_cast<std::uint64_t>(r)) * kTable);
    }
    std::uint64_t s(std::uint64_t offset) const { return scratch.address() + offset; }

    void emit(vk::Cmd& c, const char* name, int l, const vk::Buffer& b, std::uint64_t offset, std::uint32_t npos, std::uint32_t width) {
        if (!tap) return;
        tap(c, {name, l, &b, offset, npos, width});
        c.barrier();
    }

    void row_quant(vk::Cmd& c, RowKind kind, std::uint64_t src, std::uint64_t dst, std::uint64_t rope, std::int64_t first, std::uint32_t modulo,
                   std::uint32_t rows, std::uint32_t per_rope = 1) {
        const RowQuantPush p{src, dst, rope, static_cast<std::uint32_t>(first), modulo, per_rope};
        c.dispatch(quant[kind], &p, kRowQuantPush, kind <= kKv ? 8 : 1, rows);
    }

    void select(vk::Cmd& c, int l) {
        const std::uint32_t ratio = static_cast<std::uint32_t>(cfg.ratio[l]), first = static_cast<std::uint32_t>(size);
        const std::uint32_t groups = (first + n) / ratio, bs = static_cast<std::uint32_t>(std::max(cfg.candidate_block_size, 1));
        const bool two_level = cfg.candidate_source >= 0 && l > cfg.candidate_source;
        if (!groups) {
            c.fill(scratch, at.counts, kBatch * 4, 0);
            if (l == cfg.candidate_source) c.fill(scratch, at.cand_counts, kBatch * 4, 0);
            c.barrier();
            return;
        }
        ScorePush p{sources[cfg.kv_source[l]].keys.address(), s(at.packed_q), s(at.iw), s(at.scores), s(at.cand), s(at.cand_counts),
                    groups, 0, first, ratio, n, bs, 0.25f / std::sqrt(static_cast<float>(kIndexHeads * kIndexWidth))};
        if (two_level) p.n = std::min((groups + bs - 1) / bs, static_cast<std::uint32_t>(cfg.candidate_blocks)) * bs;
        p.stride = (p.n + 1023) / 1024 * 1024;
        c.dispatch(two_level ? score_list : score, &p, kScorePush, (p.n + 63) / 64, 1, two_level ? n : 1);
        c.barrier();
        TopK::Call t;
        t.npos = n;
        if (l == cfg.candidate_source) {
            const std::uint32_t blocks = (groups + bs - 1) / bs;
            const BlockPush b{s(at.scores), s(at.blocks), groups, p.stride, (blocks + 1023) / 1024 * 1024, first, ratio, bs};
            c.dispatch(best, &b, kBlockPush, (blocks + 63) / 64, n);
            c.barrier();
            t.keys = s(at.blocks), t.n = blocks, t.stride = b.out_stride, t.k = static_cast<std::uint32_t>(cfg.candidate_blocks);
            t.ids = s(at.cand), t.counts = s(at.cand_counts), t.id_stride = kCandStride;
            topk.record(c, t);
        }
        t.keys = s(at.scores), t.n = p.n, t.stride = p.stride, t.k = static_cast<std::uint32_t>(cfg.index_top_k);
        t.ids = s(at.ids), t.counts = s(at.counts), t.id_stride = kSelStride;
        if (two_level) t.blocks = s(at.cand), t.block_size = bs;
        topk.record(c, t);
    }

    vk::Status record(vk::Cmd& c, int l, std::uint64_t x, std::uint64_t out) {
        const LayerWeights& w = layers[l];
        const bool compressed = cfg.ratio[l] > 0, source = compressed && cfg.is_kv_source(l), index = compressed && cfg.is_index_source(l);
        const std::int64_t ratio = std::max(cfg.ratio[l], 1), done = size / ratio, total = (size + n) / ratio;
        const auto fresh = static_cast<std::uint32_t>(source ? total - done : 0);
        using Step = gops::DenseRunner::Step;

        Step steps[8];
        std::size_t k = 0;
        steps[k++] = {w.q_a, x, s(at.qr)};
        steps[k++] = {w.kv, x, s(at.kv)};
        if (source) steps[k++] = {w.comp_kv, x, s(ratio == 1 ? at.latent : at.value)};
        if (source && ratio > 1) steps[k++] = {w.comp_gate, x, s(at.gate)};
        if (index) steps[k++] = {w.index_weight, x, s(at.iw)};
        if (auto e = dense.record(c, opt.act, n, {steps, k}); !e.ok()) return e;

        if (auto e = stream.rms_norm(c, s(at.qr), w.q_norm, w.q_a.rows, n, s(at.qr), false); !e.ok()) return e;
        if (auto e = stream.rms_norm(c, s(at.kv), w.kv_norm, kWidth, n, s(at.kv)); !e.ok()) return e;
        if (source) {
            if (ratio > 1) {
                const std::uint64_t raw = sources[l].raw.address();
                SmallPush p{s(at.value), 0, raw, kWidth, static_cast<std::uint32_t>(size), kRawRing, 0};
                c.dispatch(store, &p, kSmallPush, kWidth / 64, n);
                p.a = s(at.gate), p.o = raw + kRawRing * kWidth * 4ull;
                c.dispatch(store, &p, kSmallPush, kWidth / 64, n);
                c.barrier();
                if (fresh) {
                    p.a = raw, p.b = raw + kRawRing * kWidth * 4ull, p.o = s(at.latent), p.first = static_cast<std::uint32_t>(done);
                    c.dispatch(pool, &p, kSmallPush, kWidth / 64, fresh);
                    c.barrier();
                }
            }
            if (fresh)
                if (auto e = stream.rms_norm(c, s(at.latent), w.comp_norm, kWidth, fresh, s(at.latent)); !e.ok()) return e;
        }

        // The window row depends only on kv: beside the products below.
        const std::uint64_t ring = rings.address() + std::uint64_t{kRing} * kWidth * 4 * static_cast<std::uint64_t>(l);
        const bool beside = stream.overlap();
        if (beside) row_quant(c, kFp8, s(at.kv), ring, query_rope(l), size, kRing, n);
        k = 0;
        steps[k++] = {w.q_b, s(at.qr), s(at.q)};
        if (index) steps[k++] = {w.index_q, s(at.qr), s(at.iq)};
        if (auto e = dense.record(c, opt.act, n, {steps, k}); !e.ok()) return e;
        if (fresh) {
            steps[0] = {w.index_k, s(at.latent), s(at.key)};
            if (auto e = dense.record(c, opt.act, fresh, {steps, 1}); !e.ok()) return e;
            if (auto e = stream.rms_norm(c, s(at.key), w.index_k_norm, kIndexWidth, fresh, s(at.key)); !e.ok()) return e;
            emit(c, "compressed_latent", l, scratch, at.latent, fresh, kWidth);
        }

        if (!beside) row_quant(c, kFp8, s(at.kv), ring, query_rope(l), size, kRing, n);
        if (fresh) {
            row_quant(c, kKv, s(at.latent), sources[l].groups.address(), group_rope(l), done, 0xffffffffu, fresh);
            row_quant(c, kKey, s(at.key), sources[l].keys.address(), group_rope(l), done, 0xffffffffu, fresh);
        }
        if (index) row_quant(c, kQuery, s(at.iq), s(at.packed_q), query_rope(l), 0, 0xffffffffu, n * kIndexHeads, kIndexHeads);
        if (!beside || fresh || index) c.barrier();
        emit(c, "window_kv", l, scratch, at.kv, n, kWidth);
        if (fresh) {
            emit(c, "compressed_kv", l, scratch, at.latent, fresh, kWidth);
            emit(c, "index_k", l, scratch, at.key, fresh, kIndexWidth);
        }
        if (index) {
            emit(c, "index_q", l, scratch, at.iq, n, kIndexHeads * kIndexWidth);
            select(c, l);
            emit(c, "selection_counts", l, scratch, at.counts, n, 1);
            emit(c, "selection", l, scratch, at.ids, n, kSelStride);
        }

        CoreCall a;
        a.npos = n, a.q = s(at.q), a.rope = query_rope(l), a.sink = w.sink, a.ring = ring, a.ring_rows = kRing, a.ranges = param(0), a.out = s(at.values);
        Selection chosen;
        if (compressed) {
            chosen = {sources[cfg.kv_source[l]].groups.address(), s(at.ids), s(at.counts)};
            a.selection = &chosen;
        }
        if (auto e = core.record(c, a); !e.ok()) return e;
        emit(c, "attn_q", l, scratch, at.q, n, kHeads * kWidth);
        emit(c, "attn_values", l, scratch, at.values, n, kHeads * kWidth);

        const auto groups = static_cast<std::uint32_t>(cfg.o_groups), rank = static_cast<std::uint32_t>(cfg.o_rank), width = kHeads / groups * kWidth;
        const std::uint64_t group_bytes = vk::wtype_row_bytes(w.o_a.type, width) * rank;
        for (std::uint32_t g = 0; g < groups; ++g)
            steps[g] = {{w.o_a.address + g * group_bytes, w.o_a.type, rank, width}, s(at.values) + std::uint64_t{g} * width * 4,
                        s(n == 1 ? at.low : at.parts) + std::uint64_t{g} * n * rank * 4, kHeads * kWidth};
        if (auto e = dense.record(c, opt.act, n, {steps, groups}); !e.ok()) return e;
        if (n > 1) {
            const SmallPush p{s(at.parts), 0, s(at.low), rank, 0, groups, n};
            c.dispatch(join, &p, kSmallPush, (rank + 63) / 64, groups * n);
            c.barrier();
        }
        steps[0] = {w.o_b, s(at.low), out};
        return dense.record(c, opt.act, n, {steps, 1});
    }
};

Attention::Attention(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Attention::~Attention() = default;

std::uint64_t Attention::state_bytes(const model::Config& c, std::uint32_t context_max) {
    const Scratch s(c, context_max);
    std::uint64_t bytes = s.bytes + TopK::bytes(s.groups_max + 1024) + std::uint64_t{kRing} * kWidth * 4 * static_cast<std::uint64_t>(c.n_layers);
    for (int l = 0; l < c.n_layers; ++l) {
        if (c.ratio[l] <= 0 || !c.is_kv_source(l)) continue;
        bytes += std::uint64_t{source_groups(c, l, context_max)} * (kKvBytes + kKeyBytes);
        if (c.ratio[l] > 1) bytes += 2ull * kRawRing * kWidth * 4;
    }
    return bytes;
}

vk::Result<std::unique_ptr<Attention>> Attention::create(vk::Kernels& kernels, gops::StreamOps& stream, gops::DenseRunner& dense, AttentionCore& core,
                                                         const model::Config& cfg, std::vector<LayerWeights> layers, const Options& options) {
    const model::Config& c = cfg;
    if (c.n_heads != static_cast<int>(kHeads) || c.head_dim != static_cast<int>(kWidth) || c.rope_dim != static_cast<int>(kRope) || c.window > 128 || c.window < 1 ||
        c.index_heads != static_cast<int>(kIndexHeads) || c.index_head_dim != static_cast<int>(kIndexWidth) || c.index_top_k > static_cast<int>(kSelStride) ||
        c.candidate_blocks > static_cast<int>(kCandStride) || c.o_groups < 1 || c.o_groups > 8 || kHeads % static_cast<std::uint32_t>(c.o_groups))
        return bad("attention shape not supported");
    for (int l = 0; l < c.n_layers; ++l)
        if (c.ratio[l] < 0 || c.ratio[l] > 2) return bad("compression ratio not supported");
    if (layers.size() != static_cast<std::size_t>(c.n_layers) || !options.context_max || options.context_max % 16) return bad("attention options");

    auto i = std::make_unique<Impl>(kernels, stream, dense, core, cfg, std::move(layers), options);
    vk::Device& dev = kernels.device();
    for (std::uint32_t kind = 0; kind < kRowKinds; ++kind)
        if (auto s = make_pipeline(dev, i->quant[kind], spirv_row_quant, kRowQuantPush, "row_quant", {{0, kind}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->store, spirv_small, kSmallPush, "store", {{0, 0}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->pool, spirv_small, kSmallPush, "pool", {{0, 1}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->join, spirv_small, kSmallPush, "join", {{0, 2}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->score, spirv_index_score, kScorePush, "index_score", {{0, 0}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->score_list, spirv_index_score, kScorePush, "index_score_list", {{0, 1}}); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->best, spirv_block_best, kBlockPush, "block_best"); !s.ok()) return s;
    if (auto s = i->topk.create(dev, i->at.groups_max + 1024); !s.ok()) return s;

    const auto make = [&](vk::Buffer& b, std::uint64_t bytes, vk::Memory where, const char* name) -> vk::Status {
        auto r = dev.buffer(bytes, where, name);
        if (!r.ok()) return r.status();
        b = std::move(*r);
        return {};
    };
    if (auto s = make(i->scratch, i->at.bytes, vk::Memory::Device, "attention scratch"); !s.ok()) return s;
    if (auto s = make(i->rings, std::uint64_t{kRing} * kWidth * 4 * static_cast<std::uint64_t>(c.n_layers), vk::Memory::Device, "window KV"); !s.ok()) return s;
    if (auto s = make(i->params, kFrames * i->frame_bytes(), vk::Memory::DeviceMapped, "attention parameters"); !s.ok()) return s;
    i->sources.resize(static_cast<std::size_t>(c.n_layers));
    for (int l = 0; l < c.n_layers; ++l) {
        if (c.ratio[l] <= 0 || !c.is_kv_source(l)) continue;
        const std::uint64_t groups = source_groups(c, l, options.context_max);
        if (auto s = make(i->sources[l].groups, groups * kKvBytes, vk::Memory::Device, "compressed KV"); !s.ok()) return s;
        if (auto s = make(i->sources[l].keys, groups * kKeyBytes, vk::Memory::Device, "index keys"); !s.ok()) return s;
        if (c.ratio[l] > 1)
            if (auto s = make(i->sources[l].raw, 2ull * kRawRing * kWidth * 4, vk::Memory::Device, "compressor inputs"); !s.ok()) return s;
    }
    return std::unique_ptr<Attention>(new Attention(std::move(i)));
}

std::int64_t Attention::size() const { return impl_->size; }
std::int64_t Attention::min_size() const { return std::max<std::int64_t>(impl_->longest - kRewind, 0); }

vk::Status Attention::truncate(std::int64_t size) {
    Impl& d = *impl_;
    if (d.open) return bad("truncate during a pass");
    if (size == 0) {
        d.size = d.longest = 0;
        d.broken = false;
        return {};
    }
    if (d.broken || size < min_size() || size > d.size) return bad("truncate: size out of range");
    d.size = size;
    return {};
}

vk::Status Attention::begin_pass(std::uint32_t n) {
    Impl& d = *impl_;
    if (d.open || d.broken) return bad("begin_pass: previous pass open or failed");
    if (n < 1 || n > kBatch || d.size + n > d.opt.context_max) return bad("begin_pass: too many positions");
    d.frame = (d.frame + 1) % kFrames;
    d.n = n;
    d.next_layer = 0;
    d.open = true;
    auto* host = static_cast<std::uint8_t*>(d.params.mapped()) + d.frame * d.frame_bytes();
    std::uint32_t ranges[2 * kBatch] = {};
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::int64_t end = d.size + i + 1, count = std::min<std::int64_t>(end, d.cfg.window);
        ranges[2 * i] = static_cast<std::uint32_t>(end - count);
        ranges[2 * i + 1] = static_cast<std::uint32_t>(count);
    }
    std::memcpy(host, ranges, sizeof ranges);
    float table[kBatch * kRope];
    rope_table(d.window_rope, d.size, n, table);
    std::memcpy(host + Impl::kRanges, table, n * kRopeRow);
    rope_table(d.compress_rope, d.size, n, table);
    std::memcpy(host + Impl::kRanges + Impl::kTable, table, n * kRopeRow);
    for (std::size_t r = 0; r < d.ratios.size(); ++r) {
        const std::int64_t ratio = d.ratios[r], done = d.size / ratio;
        for (std::int64_t g = done; g < (d.size + n) / ratio; ++g) rope_table(d.compress_rope, g * ratio, 1, table + (g - done) * kRope);
        std::memcpy(host + Impl::kRanges + (2 + r) * Impl::kTable, table, sizeof table);
    }
    return {};
}

vk::Status Attention::record(vk::Cmd& c, int layer, std::uint64_t x, std::uint64_t out) {
    Impl& d = *impl_;
    if (!d.open || layer != d.next_layer || layer >= d.cfg.n_layers) return bad("attention layers must be recorded in order inside a pass");
    ++d.next_layer;
    return d.record(c, layer, x, out);
}

void Attention::end_pass(bool ok) {
    Impl& d = *impl_;
    if (!d.open) return;
    d.open = false;
    if (!ok) {
        d.broken = true;
        return;
    }
    d.size += d.n;
    d.longest = std::max(d.longest, d.size);
}

void Attention::set_act(vk::Act act) { impl_->opt.act = act; }
void Attention::set_tap(Tap tap) { impl_->tap = std::move(tap); }

}  // namespace eng::gattn
