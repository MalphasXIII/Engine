#include <cmath>
#include <vector>

#include "eng/gattn/attention.h"
#include "internal.h"

namespace eng::gattn {

vk::Status make_pipeline(vk::Device& dev, vk::Pipeline& out, std::span<const std::uint32_t> code, std::uint32_t push, const char* name,
                         std::vector<std::pair<std::uint32_t, std::uint32_t>> constants) {
    auto p = dev.pipeline({code, push, std::move(constants), 64, name});
    if (!p.ok()) return p.status();
    out = std::move(*p);
    return {};
}

void rope_table(const model::Rope& rope, std::int64_t first, std::uint32_t n, float* out) {
    const auto& freq = rope.freqs();
    for (std::uint32_t i = 0; i < n; ++i)
        for (const float f : freq) {
            const double angle = static_cast<float>(first + i) * f;   // rounded to float, as in model::Rope::apply
            *out++ = static_cast<float>(std::cos(angle));
            *out++ = static_cast<float>(std::sin(angle));
        }
}

namespace {
constexpr std::uint32_t kMaxSlots = 704, kMaxExtra = 64;   // as in core.glsl
struct CorePush {
    std::uint64_t q, rope, sink, ring, ranges, extra, groups, ids, counts, out, rows, weights;
    std::uint32_t ring_rows, extra_rows, slots, sel_first;
};
static_assert(sizeof(CorePush) == 112);
}  // namespace

struct AttentionCore::Impl {
    vk::Kernels& kernels;
    vk::Pipeline rotate, gather, gather_t, score, softmax, sum, quant;
    vk::Buffer scratch;
    explicit Impl(vk::Kernels& k) : kernels(k) {}
};

AttentionCore::AttentionCore(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
AttentionCore::~AttentionCore() = default;

vk::Result<std::unique_ptr<AttentionCore>> AttentionCore::create(vk::Kernels& kernels) {
    auto i = std::make_unique<Impl>(kernels);
    vk::Device& dev = kernels.device();
    const std::uint32_t push = sizeof(CorePush);
    if (auto s = make_pipeline(dev, i->rotate, spirv_core_rotate, push, "core_rotate"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->gather, spirv_core_gather, push, "core_gather"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->gather_t, spirv_core_gather_t, push, "core_gather_t"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->score, spirv_core_score, push, "core_score"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->softmax, spirv_core_softmax, push, "core_softmax"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->sum, spirv_core_sum, push, "core_sum"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, i->quant, spirv_row_quant, kRowQuantPush, "rotate_fp8", {{0, kFp8}}); !s.ok()) return s;
    auto b = dev.buffer(vk::kMaxBatch * kMaxSlots * (2 * 2048ull + 64 * 4), vk::Memory::Device, "attention rows and weights");
    if (!b.ok()) return b.status();
    i->scratch = std::move(*b);
    return std::unique_ptr<AttentionCore>(new AttentionCore(std::move(i)));
}

vk::Status AttentionCore::record(vk::Cmd& c, const CoreCall& a) {
    if (a.npos < 1 || a.npos > vk::kMaxBatch || !a.ring_rows || a.extra_rows > kMaxExtra) return {vk::Err::InvalidArgument, "attention call"};
    Impl& d = *impl_;
    CorePush p{a.q, a.rope, a.sink, a.ring, a.ranges, a.extra, 0, 0, 0, a.out, d.scratch.address(), 0,
               a.ring_rows, a.extra_rows, 0, 0};
    p.weights = p.rows + vk::kMaxBatch * kMaxSlots * 2 * 2048ull;
    p.sel_first = a.extra_rows ? 192 : 128;
    p.slots = p.sel_first;
    if (a.selection) {
        p.groups = a.selection->groups, p.ids = a.selection->ids, p.counts = a.selection->counts;
        p.slots += 512;
    }
    c.dispatch(d.rotate, &p, sizeof p, 64, a.npos);
    c.dispatch(d.gather, &p, sizeof p, p.slots, a.npos);
    c.dispatch(d.gather_t, &p, sizeof p, p.slots / 64, a.npos);
    c.barrier();
    c.dispatch(d.score, &p, sizeof p, p.slots / 64, 8, a.npos);
    c.barrier();
    c.dispatch(d.softmax, &p, sizeof p, 64, a.npos);
    c.barrier();
    c.dispatch(d.sum, &p, sizeof p, 8, 8, a.npos);
    c.barrier();
    return {};
}

vk::Status AttentionCore::rotate_fp8(vk::Cmd& c, std::uint64_t rows, std::uint32_t count, std::uint64_t rope) {
    const RowQuantPush p{rows, rows, rope, 0, 0x7fffffff, 1};
    c.dispatch(impl_->quant, &p, kRowQuantPush, 8, count);
    c.barrier();
    return {};
}

}  // namespace eng::gattn
