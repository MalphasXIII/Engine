#include "eng/gops/dense.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace eng::gops {

namespace {
// One invocation computes one row, so a matrix with few rows would keep only a few of the card's compute
// units busy, each walking through thousands of columns. Such a matrix is cut into runs of columns, computed
// as independent products, and the partial results are added in a second short step.
constexpr uint32_t kMaxParts = 20;
constexpr uint64_t kPartialBytes = 4ull << 20;   // partial results of one frame

struct Term { uint64_t src; float weight; uint32_t pad; };   // as in accumulate.comp

uint32_t& waves() {
    static uint32_t n = [] { const char* e = std::getenv("ENG_WAVES"); return e ? static_cast<uint32_t>(std::atoi(e)) : 160u; }();
    return n;
}
uint32_t parts_for(const Matrix& m) {
    // The other types have rows that may not start on 4 bytes after a cut.
    if (m.type != vk::WType::Q8_0 && m.type != vk::WType::Q5_K && m.type != vk::WType::BF16 && m.type != vk::WType::F32) return 1;
    const uint32_t blocks = m.cols / 256, groups = (m.rows + 63) / 64;
    if (m.cols % 256 || groups >= waves()) return 1;
    uint32_t best = 1;
    for (uint32_t p = 2; p <= std::min(blocks, kMaxParts); ++p)
        if (blocks % p == 0 && p * groups <= waves()) best = p;
    return best;
}
}  // namespace

struct DenseRunner::Impl {
    vk::Kernels& kernels;
    Limits limits;
    vk::Buffer jobs, records;   // [frames][steps * kMaxParts] GpuJob; [frames][record_bytes]
    vk::Buffer partial, sums;   // [frames][kPartialBytes]; [frames][steps] of Sum
    struct Sum {
        Term terms[kMaxParts * vk::kMaxBatch];
        uint32_t ranges[vk::kMaxBatch + 1], pad[3];
    };
    struct Split { uint64_t y, src; uint32_t rows, parts, count; };
    std::vector<Split> splits;
    uint32_t used_jobs = 0, used_sums = 0;
    uint64_t used_partial = 0;
    uint32_t frame = 0, used_steps = 0;
    uint32_t memory() const { return limits.shared ? 0 : frame; }
    uint64_t used_bytes = 0;

    struct Input {
        uint64_t x, records;
        uint32_t stride, cols, vectors;
        vk::Act act;
    };
    struct Item {
        vk::GpuJob job;
        vk::MatvecKind kind;
    };
    std::vector<Input> inputs;
    std::vector<Item> items;

    Impl(vk::Kernels& k, const Limits& l) : kernels(k), limits(l) {
        inputs.reserve(l.steps);
        items.reserve(l.steps * kMaxParts);
        splits.reserve(l.steps);
    }
};

DenseRunner::DenseRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
DenseRunner::~DenseRunner() = default;

vk::Result<std::unique_ptr<DenseRunner>> DenseRunner::create(vk::Kernels& kernels, const Limits& l) {
    if (!l.steps || !l.frames || !l.record_bytes || l.record_bytes % 64) return vk::Status{vk::Err::InvalidArgument, "dense limits"};
    auto i = std::make_unique<Impl>(kernels, l);
    auto j = kernels.device().buffer(uint64_t{l.frames} * l.steps * kMaxParts * sizeof(vk::GpuJob), vk::Memory::DeviceMapped, "dense jobs");
    if (!j.ok()) return j.status();
    auto r = kernels.device().buffer((l.shared ? 1 : l.frames) * l.record_bytes, vk::Memory::Device, "dense activations");
    if (!r.ok()) return r.status();
    auto p = kernels.device().buffer((l.shared ? 1 : l.frames) * kPartialBytes, vk::Memory::Device, "dense partial results");
    if (!p.ok()) return p.status();
    auto t = kernels.device().buffer(uint64_t{l.frames} * l.steps * sizeof(Impl::Sum), vk::Memory::DeviceMapped, "dense sums");
    if (!t.ok()) return t.status();
    i->partial = std::move(*p);
    i->sums = std::move(*t);
    i->jobs = std::move(*j);
    i->records = std::move(*r);
    return std::unique_ptr<DenseRunner>(new DenseRunner(std::move(i)));
}

void DenseRunner::set_waves(uint32_t n) { waves() = n; }
void DenseRunner::begin() {
    impl_->frame = (impl_->frame + 1) % impl_->limits.frames;
    impl_->used_steps = 0;
    impl_->used_bytes = 0;
    impl_->used_jobs = impl_->used_sums = 0;
    impl_->used_partial = 0;
}

vk::Status DenseRunner::record(vk::Cmd& c, vk::Act act, uint32_t npos, std::span<const Step> steps) {
    Impl& d = *impl_;
    if (npos < 1 || npos > vk::kMaxBatch) return {vk::Err::InvalidArgument, "dense: 1 to 8 vectors"};
    if (d.used_steps + steps.size() > d.limits.steps) return {vk::Err::InvalidArgument, "dense: too many products in this frame"};
    d.inputs.clear();
    d.items.clear();
    d.splits.clear();
    uint64_t bytes = d.used_bytes;
    for (const Step& s : steps) {
        if (!vk::wtype_row_bytes(s.w.type, s.w.cols) || !s.w.rows) return {vk::Err::InvalidArgument, "dense: unsupported matrix"};
        const vk::Act a = s.w.type == vk::WType::BF16 || s.w.type == vk::WType::F32 ? vk::Act::F32 : act;
        const uint32_t stride = s.x_stride ? s.x_stride : s.w.cols, vectors = s.vectors ? s.vectors : npos, count = s.count ? s.count : vectors;
        if (vectors > vk::kMaxBatch || count > vk::kMaxBatch) return {vk::Err::InvalidArgument, "dense: 1 to 8 vectors"};
        auto in = std::find_if(d.inputs.begin(), d.inputs.end(),
                               [&](const Impl::Input& i) { return i.x == s.x && i.stride == stride && i.cols == s.w.cols && i.vectors == vectors && i.act == a; });
        if (in == d.inputs.end()) {
            d.inputs.push_back({s.x, d.records.address() + d.memory() * d.limits.record_bytes + bytes, stride, s.w.cols, vectors, a});
            in = d.inputs.end() - 1;
            bytes += (vk::act_bytes(a, s.w.cols, vectors) + 63) / 64 * 64;
        }
        const uint64_t out = uint64_t{s.w.rows} * count * 4;
        uint32_t parts = parts_for(s.w);
        if (d.used_partial + parts * out > kPartialBytes) parts = 1;
        const uint64_t to = d.partial.address() + d.memory() * kPartialBytes + d.used_partial;
        const uint32_t cols = s.w.cols / parts;
        for (uint32_t p = 0; p < parts; ++p) {
            vk::GpuJob job = vk::matvec_job(s.w.type, s.w.address + p * vk::wtype_row_bytes(s.w.type, cols), s.w.rows, cols,
                                            in->records + p * vk::act_bytes(a, cols, vectors), vectors, parts > 1 ? to + p * out : s.y, s.slots);
            job.row_bytes = static_cast<uint32_t>(vk::wtype_row_bytes(s.w.type, s.w.cols));
            d.items.push_back({job, {s.w.type, a, count, 64, false}});
        }
        if (parts > 1) {
            d.splits.push_back({s.y, to, s.w.rows, parts, count});
            d.used_partial += parts * out;
        }
    }
    if (bytes > d.limits.record_bytes) return {vk::Err::InvalidArgument, "dense: not enough activation memory in this frame"};
    d.used_bytes = bytes;

    for (const Impl::Input& i : d.inputs)
        if (auto s = d.kernels.record_act(c, i.act, i.x, i.stride, i.cols, i.vectors, i.records); !s.ok()) return s;
    c.barrier();
    // Same kernel and same size share one dispatch.
    std::sort(d.items.begin(), d.items.end(), [](const Impl::Item& a, const Impl::Item& b) {
        return a.kind != b.kind ? a.kind < b.kind : a.job.rows < b.job.rows;
    });
    const uint64_t first = uint64_t{d.frame} * d.limits.steps * kMaxParts + d.used_jobs;
    auto* host = static_cast<vk::GpuJob*>(d.jobs.mapped()) + first;
    for (std::size_t i = 0; i < d.items.size(); ++i) std::memcpy(host + i, &d.items[i].job, sizeof(vk::GpuJob));
    d.used_steps += static_cast<uint32_t>(steps.size());
    d.used_jobs += static_cast<uint32_t>(d.items.size());
    for (std::size_t i = 0; i < d.items.size();) {
        std::size_t end = i + 1;
        while (end < d.items.size() && d.items[end].kind == d.items[i].kind && d.items[end].job.rows == d.items[i].job.rows) ++end;
        const uint64_t at = d.jobs.address() + (first + i) * sizeof(vk::GpuJob);
        for (std::size_t k = i; k < end; ++k) c.note(uint64_t{d.items[k].job.rows} * vk::wtype_row_bytes(d.items[k].kind.type, d.items[k].job.cols));
        if (auto s = d.kernels.record_matvec(c, d.items[i].kind, at, static_cast<uint32_t>(end - i), d.items[i].job.rows); !s.ok()) return s;
        i = end;
    }
    c.barrier();
    if (d.splits.empty()) return {};
    for (const Impl::Split& split : d.splits) {
        const uint64_t index = uint64_t{d.frame} * d.limits.steps + d.used_sums++;
        Impl::Sum sum{};
        uint32_t n = 0;
        for (uint32_t v = 0; v < split.count; ++v) {
            for (uint32_t p = 0; p < split.parts; ++p) sum.terms[n++] = {split.src + (uint64_t{p} * split.count + v) * split.rows * 4, 1.0f, 0};
            sum.ranges[v + 1] = n;
        }
        std::memcpy(static_cast<Impl::Sum*>(d.sums.mapped()) + index, &sum, sizeof sum);
        const uint64_t at = d.sums.address() + index * sizeof(Impl::Sum);
        if (auto s = d.kernels.record_accumulate(c, at, at + offsetof(Impl::Sum, ranges), split.count, split.rows, split.y, false); !s.ok()) return s;
    }
    c.barrier();
    return {};
}

}  // namespace eng::gops
