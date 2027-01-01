#include "internal.h"

namespace eng::gattn {

namespace {
constexpr std::uint64_t kStateBytes = 260 * 4, kChunk = 1024;   // as in topk.glsl
struct Push {
    std::uint64_t keys, state, chunks, ids, counts, blocks;
    std::uint32_t n, stride, k, pass, id_stride, block_size;
};
static_assert(sizeof(Push) == 72);
}  // namespace

std::uint64_t TopK::bytes(std::uint32_t max_n) { return vk::kMaxBatch * (kStateBytes + (max_n / kChunk + 2) * 8); }

vk::Status TopK::create(vk::Device& dev, std::uint32_t max_n) {
    if (auto s = make_pipeline(dev, hist_, spirv_topk_hist, sizeof(Push), "topk_hist"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, pick_, spirv_topk_pick, sizeof(Push), "topk_pick"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, count_, spirv_topk_count, sizeof(Push), "topk_count"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, scan_, spirv_topk_scan, sizeof(Push), "topk_scan"); !s.ok()) return s;
    if (auto s = make_pipeline(dev, write_, spirv_topk_write, sizeof(Push), "topk_write"); !s.ok()) return s;
    auto b = dev.buffer(bytes(max_n), vk::Memory::Device, "group selection");
    if (!b.ok()) return b.status();
    state_ = std::move(*b);
    return {};
}

void TopK::record(vk::Cmd& c, const Call& a) {
    // The histograms must start at zero; topk_pick clears them again after each use. Filling every time
    // also covers a pass that was recorded but never ran.
    c.fill(state_, 0, vk::kMaxBatch * kStateBytes, 0);
    if (!a.n) {
        c.barrier();
        return;
    }
    c.barrier();
    Push p{a.keys, state_.address(), state_.address() + vk::kMaxBatch * kStateBytes, a.ids, a.counts, a.blocks,
           a.n, a.stride, a.k, 0, a.id_stride, a.block_size};
    for (p.pass = 0; p.pass < 4; ++p.pass) {
        c.dispatch(hist_, &p, sizeof p, (a.n + 2047) / 2048, a.npos);
        c.barrier();
        c.dispatch(pick_, &p, sizeof p, a.npos);
        c.barrier();
    }
    const std::uint32_t chunks = (a.n + 1023) / 1024;
    c.dispatch(count_, &p, sizeof p, chunks, a.npos);
    c.barrier();
    c.dispatch(scan_, &p, sizeof p, a.npos);
    c.barrier();
    c.dispatch(write_, &p, sizeof p, chunks, a.npos);
    c.barrier();
}

}  // namespace eng::gattn
