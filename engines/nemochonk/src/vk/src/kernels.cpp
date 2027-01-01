#include "vk/kernels.h"

#include <algorithm>
#include <cstring>

#include "shaders_embedded.h"

// Codebooks of the IQ formats: data owned by eng_quant (src/quant/src/codebooks_ggml.cpp).
namespace eng::quant::detail {
extern const uint64_t iq1_grid[2048];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2xs_grid[512];
}  // namespace eng::quant::detail

namespace eng::vk {
namespace {

constexpr uint64_t kGridIq1 = 0;            // 2048 x 8 bytes, g + 1; then 2048 x 16 bits, 2 bits each
constexpr uint64_t kGridIq2xxs = 20480;
constexpr uint64_t kGridIq2xs = kGridIq2xxs + 2048;
constexpr uint64_t kGridBytes = kGridIq2xs + 4096;

Status bad(std::string m) { return {Err::InvalidArgument, std::move(m)}; }
uint32_t groups(uint64_t n) { return static_cast<uint32_t>((n + 63) / 64); }

struct Term { uint64_t src; float weight; uint32_t pad; };

Status check_kind(WType t, Act a, uint32_t batch) {
    if (batch < 1 || batch > kMaxBatch) return bad("batch must be 1..8");
    if ((t == WType::BF16 || t == WType::F32) && a != Act::F32) return bad("F32 and BF16 need Act::F32");
    if (t != WType::Q1_0 && a == Act::I8Planar) return bad("I8Planar is for Q1_0 only");
    return {};
}

}  // namespace

const char* wtype_name(WType t) {
    switch (t) {
        case WType::F32: return "F32";
        case WType::Q8_0: return "Q8_0";
        case WType::Q5_K: return "Q5_K";
        case WType::IQ2_XXS: return "IQ2_XXS";
        case WType::IQ2_XS: return "IQ2_XS";
        case WType::IQ1_S: return "IQ1_S";
        case WType::IQ1_M: return "IQ1_M";
        case WType::BF16: return "BF16";
        case WType::MXFP4: return "MXFP4";
        case WType::Q1_0: return "Q1_0";
        case WType::S2: return "S2";
    }
    return "?";
}

uint64_t wtype_row_bytes(WType t, uint64_t cols) {
    if (!cols) return 0;
    if (t == WType::Q8_0) return cols % 64 ? 0 : cols / 32 * 34;
    if (t == WType::F32) return cols % 64 ? 0 : cols * 4;
    if (t == WType::BF16) return cols % 64 ? 0 : cols * 2;
    if (t == WType::S2) return cols % 128 ? 0 : cols / 4 + 4;
    if (t == WType::MXFP4) return cols % 128 ? 0 : cols / 32 * 17;
    if (cols % 256) return 0;
    switch (t) {
        case WType::Q5_K: return cols / 256 * 176;
        case WType::IQ2_XXS: return cols / 256 * 66;
        case WType::IQ2_XS: return cols / 256 * 74;
        case WType::IQ1_S: return cols / 256 * 50;
        case WType::IQ1_M: return cols / 256 * 56;
        case WType::Q1_0: return cols / 128 * 18;
        default: return 0;
    }
}

const char* act_name(Act a) {
    switch (a) {
        case Act::I8: return "i8";
        case Act::F32: return "f32";
        case Act::F16: return "f16";
        case Act::I8Planar: return "i8planar";
    }
    return "?";
}

uint64_t act_bytes(Act a, uint64_t n, uint32_t nvec) {
    const uint64_t record = a == Act::F32 ? 76 * 4 : a == Act::F16 ? 44 * 4 : 24 * 4;
    return n / 64 * nvec * record;
}

GpuJob matvec_job(WType t, uint64_t w, uint32_t rows, uint32_t cols, uint64_t x, uint32_t nvec, uint64_t y, uint32_t slots) {
    GpuJob j;
    j.w = w; j.x = x; j.y = y;
    j.row_bytes = static_cast<uint32_t>(wtype_row_bytes(t, cols));
    j.cols = cols; j.rows = rows; j.slots = slots; j.nvec = nvec;
    return j;
}

Result<std::unique_ptr<Kernels>> Kernels::create(Device& dev) {
    std::unique_ptr<Kernels> k(new Kernels(dev));
    auto staging = dev.buffer(kGridBytes, Memory::Upload, "codebook staging");
    if (!staging.ok()) return staging.status();
    auto grids = dev.buffer(kGridBytes, Memory::Device, "codebooks");
    if (!grids.ok()) return grids.status();
    k->grids_ = std::move(*grids);
    std::vector<uint64_t> tab(kGridBytes / 8);
    for (int i = 0; i < 2048; ++i) {
        uint64_t bytes = 0, pairs = 0;
        for (int j = 0; j < 8; ++j) {
            const uint64_t v = static_cast<uint64_t>(static_cast<int8_t>(quant::detail::iq1_grid[i] >> (8 * j)) + 1);
            bytes |= v << (8 * j);
            pairs |= v << (2 * j);
        }
        tab[i] = bytes;
        tab[2048 + i / 4] |= pairs << (16 * (i % 4));
    }
    std::memcpy(&tab[kGridIq2xxs / 8], quant::detail::iq2xxs_grid, 2048);
    std::memcpy(&tab[kGridIq2xs / 8], quant::detail::iq2xs_grid, 4096);
    std::memcpy(staging->mapped(), tab.data(), kGridBytes);
    auto c = dev.cmd(0);
    if (!c.ok()) return c.status();
    if (Status s = c->begin(); !s.ok()) return s;
    c->copy(*staging, 0, k->grids_, 0, kGridBytes);
    c->barrier();
    if (Status s = c->end(); !s.ok()) return s;
    auto t = dev.submit(0, *c);
    if (!t.ok()) return t.status();
    if (Status s = dev.wait(*t); !s.ok()) return s;

    for (uint32_t m = 0; m < 4; ++m) {
        auto p = dev.pipeline({spirv_act, 24, {{0, m}}, 64, "act"});
        if (!p.ok()) return p.status();
        k->act_[m] = std::move(*p);
    }
    auto p = dev.pipeline({spirv_accumulate, 32, {}, 64, "accumulate"});
    if (!p.ok()) return p.status();
    k->accumulate_ = std::move(*p);
    return k;
}

uint64_t Kernels::grid(WType t) const {
    switch (t) {
        case WType::IQ1_S:
        case WType::IQ1_M: return grids_.address() + kGridIq1;
        case WType::IQ2_XXS: return grids_.address() + kGridIq2xxs;
        case WType::IQ2_XS: return grids_.address() + kGridIq2xs;
        default: return 0;
    }
}

Result<const Pipeline*> Kernels::matvec_pipeline(const MatvecKind& k) {
    if (Status s = check_kind(k.type, k.act, k.batch); !s.ok()) return s;
    if (k.subgroup != 32 && k.subgroup != 64) return bad("subgroup must be 32 or 64");
    std::lock_guard lock(mutex_);
    if (auto it = matvec_.find(k); it != matvec_.end()) return &it->second;
    auto p = dev_.pipeline({spirv_matvec, 16,
                            {{0, static_cast<uint32_t>(k.act)}, {1, k.batch}, {2, static_cast<uint32_t>(k.type)}, {3, k.compact_grid ? 1u : 0u}},
                            k.subgroup, wtype_name(k.type)});
    if (!p.ok()) return p.status();
    return &matvec_.emplace(k, std::move(*p)).first->second;
}

Result<const Pipeline*> Kernels::hidden_pipeline(WType gate, WType up, Act a, uint32_t batch) {
    if (Status s = check_kind(gate, a, batch); !s.ok()) return s;
    if (Status s = check_kind(up, a, batch); !s.ok()) return s;
    const uint64_t key = static_cast<uint64_t>(gate) << 24 | static_cast<uint64_t>(up) << 16 | static_cast<uint64_t>(a) << 8 | batch;
    std::lock_guard lock(mutex_);
    if (auto it = hidden_.find(key); it != hidden_.end()) return &it->second;
    auto p = dev_.pipeline({spirv_expert_hidden, 24,
                            {{0, static_cast<uint32_t>(a)}, {1, batch}, {2, static_cast<uint32_t>(gate)}, {4, static_cast<uint32_t>(up)}},
                            64, "expert_hidden"});
    if (!p.ok()) return p.status();
    return &hidden_.emplace(key, std::move(*p)).first->second;
}

Status Kernels::record_act(Cmd& c, Act a, uint64_t x, uint32_t stride, uint32_t n, uint32_t nvec, uint64_t records) {
    if (n % 64 || !n || !nvec) return bad("activation length must be a multiple of 64");
    struct { uint64_t x, dst; uint32_t stride, nvec; } push{x, records, stride, nvec};
    c.dispatch(act_[static_cast<uint32_t>(a)], &push, sizeof push, n / 64, nvec);
    return {};
}

Status Kernels::record_matvec(Cmd& c, const MatvecKind& k, uint64_t jobs, uint32_t count, uint32_t max_rows) {
    auto p = matvec_pipeline(k);
    if (!p.ok()) return p.status();
    const uint64_t push[2] = {jobs, grid(k.type)};
    c.dispatch(**p, push, sizeof push, groups(max_rows), count);
    return {};
}

Status Kernels::record_hidden(Cmd& c, WType gate, WType up, Act a, uint32_t batch, uint64_t jobs, uint32_t count, uint32_t rows) {
    if (rows % 64) return bad("the hidden size must be a multiple of 64");
    auto p = hidden_pipeline(gate, up, a, batch);
    if (!p.ok()) return p.status();
    const uint64_t push[3] = {jobs, grid(gate), grid(up)};
    c.dispatch(**p, push, sizeof push, rows / 64, count);
    return {};
}

Status Kernels::record_accumulate(Cmd& c, uint64_t terms, uint64_t ranges, uint32_t npos, uint32_t n, uint64_t out, bool add) {
    struct { uint64_t terms, ranges, dst; uint32_t n, add; } push{terms, ranges, out, n, add ? 1u : 0u};
    c.dispatch(accumulate_, &push, sizeof push, groups(n), npos);
    return {};
}

// ---- ExpertRunner ----------------------------------------------------------------------------

namespace {
// Host-written parameters: hidden jobs, down jobs, terms, ranges.
struct ParamLayout {
    uint64_t down, terms, ranges, bytes;
    explicit ParamLayout(const ExpertRunner::Shape& s)
        : down(s.max_experts * sizeof(GpuJob)), terms(2 * down), ranges(terms + s.max_uses * sizeof(Term)), bytes(ranges + 4 * (kMaxBatch + 1)) {}
};
// GPU scratch, sized for the largest activation representation.
struct ScratchLayout {
    uint64_t hidden, slabs, bytes;
    explicit ScratchLayout(const ExpertRunner::Shape& s)
        : hidden(act_bytes(Act::F32, s.n_embd, kMaxBatch)), slabs(hidden + act_bytes(Act::F32, s.n_ff, s.max_uses)),
          bytes(slabs + uint64_t{s.max_uses} * s.n_embd * 4) {}
};
}  // namespace

Result<std::unique_ptr<ExpertRunner>> ExpertRunner::create(Kernels& k, const Shape& s) {
    if (!s.n_embd || s.n_embd % 256 || !s.n_ff || s.n_ff % 256 || !s.max_experts || !s.max_uses) return bad("ExpertRunner: bad shape");
    std::unique_ptr<ExpertRunner> r(new ExpertRunner(k));
    r->s_ = s;
    auto p = k.device().buffer(ParamLayout(s).bytes, Memory::DeviceMapped, "expert parameters");
    if (!p.ok()) p = k.device().buffer(ParamLayout(s).bytes, Memory::Upload, "expert parameters");
    if (!p.ok()) return p.status();
    r->params_ = std::move(*p);
    auto b = k.device().buffer(ScratchLayout(s).bytes, Memory::Device, "expert scratch");
    if (!b.ok()) return b.status();
    r->scratch_ = std::move(*b);
    return r;
}

Status ExpertRunner::record(Cmd& c, WType gate, WType up, WType down, Act act, std::span<const ExpertUse> experts, uint64_t x,
                            uint32_t npos, uint64_t out, bool add) {
    if (npos < 1 || npos > kMaxBatch) return bad("npos must be 1..8");
    if (experts.size() > s_.max_experts) return bad("too many experts for this runner");
    const ParamLayout pl(s_);
    const ScratchLayout sl(s_);
    char* host = static_cast<char*>(params_.mapped());
    const uint64_t recs = scratch_.address() + sl.hidden, slabs = scratch_.address() + sl.slabs;

    // Experts with the same number of positions share one dispatch.
    std::vector<uint32_t> order(experts.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return experts[a].count < experts[b].count; });
    std::vector<GpuJob> hidden, project;
    std::vector<uint32_t> first_use(experts.size());
    uint32_t uses = 0;
    for (uint32_t i : order) {
        const ExpertUse& e = experts[i];
        if (e.count < 1 || e.count > npos) return bad("bad position count");
        if (uses + e.count > s_.max_uses) return bad("too many expert uses for this runner");
        first_use[i] = uses;
        uint32_t slots = 0;
        for (uint32_t v = 0; v < e.count; ++v) {
            if (e.pos[v] >= npos) return bad("bad position");
            slots |= static_cast<uint32_t>(e.pos[v]) << (4 * v);
        }
        const uint64_t rec = recs + act_bytes(act, s_.n_ff, uses);
        GpuJob h = matvec_job(gate, e.gate, s_.n_ff, s_.n_embd, scratch_.address(), npos, rec, slots);
        h.w2 = e.up;
        h.row_bytes2 = static_cast<uint32_t>(wtype_row_bytes(up, s_.n_embd));
        hidden.push_back(h);
        project.push_back(matvec_job(down, e.down, s_.n_embd, s_.n_ff, rec, e.count, slabs + uint64_t{uses} * s_.n_embd * 4));
        uses += e.count;
    }
    // Contributions are summed in the caller's expert order: the result does not depend on `order`.
    std::vector<Term> terms;
    uint32_t ranges[kMaxBatch + 1] = {};
    for (uint32_t p = 0; p < npos; ++p) {
        for (uint32_t i = 0; i < experts.size(); ++i)
            for (uint32_t v = 0; v < experts[i].count; ++v)
                if (experts[i].pos[v] == p) terms.push_back({slabs + uint64_t{first_use[i] + v} * s_.n_embd * 4, experts[i].weight[v], 0});
        ranges[p + 1] = static_cast<uint32_t>(terms.size());
    }
    if (!hidden.empty()) {
        std::memcpy(host, hidden.data(), hidden.size() * sizeof(GpuJob));
        std::memcpy(host + pl.down, project.data(), project.size() * sizeof(GpuJob));
        std::memcpy(host + pl.terms, terms.data(), terms.size() * sizeof(Term));
    }
    std::memcpy(host + pl.ranges, ranges, sizeof ranges);

    if (Status s = k_.record_act(c, act, x, s_.n_embd, s_.n_embd, npos, scratch_.address()); !s.ok()) return s;
    c.barrier();
    for (int step = 0; step < 2; ++step) {
        for (uint32_t i = 0; i < order.size();) {
            const uint32_t b = experts[order[i]].count;
            uint32_t end = i;
            while (end < order.size() && experts[order[end]].count == b) ++end;
            const uint64_t jobs = params_.address() + (step ? pl.down : 0) + i * sizeof(GpuJob);
            const Status s = step == 0 ? k_.record_hidden(c, gate, up, act, b, jobs, end - i, s_.n_ff)
                                       : k_.record_matvec(c, {down, act, b, 64, false}, jobs, end - i, s_.n_embd);
            if (!s.ok()) return s;
            i = end;
        }
        c.barrier();
    }
    const uint64_t pa = params_.address();
    if (Status s = k_.record_accumulate(c, pa + pl.terms, pa + pl.ranges, npos, s_.n_embd, out, add); !s.ok()) return s;
    c.barrier();
    return {};
}

}  // namespace eng::vk
