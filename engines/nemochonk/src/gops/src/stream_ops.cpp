#include "eng/gops/stream_ops.h"

#include "shaders_embedded.h"

namespace eng::gops {

namespace {
enum Op : uint32_t { Init, Collapse, First, Mean, Expand, Swiglu, Add, kOps };
struct ElementPush {
    uint64_t a = 0, b = 0, c = 0, d = 0, o = 0;
    uint32_t count = 0, dim = 0, hc = 0;
    float limit = 0;
};
vk::Status bad(const char* m) { return {vk::Err::InvalidArgument, m}; }
constexpr uint32_t kFrames = 64;   // coefficient scratch areas, used in turn
}  // namespace

struct StreamOps::Impl {
    vk::Kernels& kernels;
    Shape s;
    vk::Pipeline element[kOps], norm, dot, coef, engram, route;
    vk::Buffer dots;   // [kFrames][8][25]
    uint32_t frame = 0;
    bool overlap = false;

    Impl(vk::Kernels& k, const Shape& shape) : kernels(k), s(shape) {}
    vk::Status run(vk::Cmd& c, Op op, ElementPush p, bool barrier = true) {
        p.dim = s.dim;
        p.hc = s.hc;
        c.dispatch(element[op], &p, sizeof p, (p.count + 63) / 64);
        if (barrier) c.barrier();
        return {};
    }
};

StreamOps::StreamOps(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
StreamOps::~StreamOps() = default;

vk::Result<std::unique_ptr<StreamOps>> StreamOps::create(vk::Kernels& kernels, const Shape& shape) {
    if (shape.hc != 4 || shape.dim % 512 || !shape.dim || shape.experts > 512) return bad("unsupported stream shape");
    auto i = std::make_unique<Impl>(kernels, shape);
    vk::Device& dev = kernels.device();
    const auto make = [&](vk::Pipeline& out, std::span<const uint32_t> code, uint32_t push, const char* name,
                          std::vector<std::pair<uint32_t, uint32_t>> constants = {}) -> vk::Status {
        auto p = dev.pipeline({code, push, std::move(constants), 64, name});
        if (!p.ok()) return p.status();
        out = std::move(*p);
        return {};
    };
    for (uint32_t op = 0; op < kOps; ++op)
        if (auto e = make(i->element[op], spirv_element, sizeof(ElementPush), "element", {{0, op}}); !e.ok()) return e;
    if (auto e = make(i->norm, spirv_rms_norm, 32, "rms_norm"); !e.ok()) return e;
    if (auto e = make(i->dot, spirv_hc_dot, 32, "hc_dot"); !e.ok()) return e;
    if (auto e = make(i->coef, spirv_hc_coef, 68, "hc_coef"); !e.ok()) return e;
    if (auto e = make(i->engram, spirv_engram, 36, "engram"); !e.ok()) return e;
    if (auto e = make(i->route, spirv_route, 28, "route"); !e.ok()) return e;
    auto b = dev.buffer(kFrames * 8 * 25 * 4, vk::Memory::Device, "hc products");
    if (!b.ok()) return b.status();
    i->dots = std::move(*b);
    return std::unique_ptr<StreamOps>(new StreamOps(std::move(i)));
}

vk::Status StreamOps::init(vk::Cmd& c, uint64_t embedding, uint32_t npos, uint64_t stream) {
    ElementPush p;
    p.a = embedding, p.o = stream, p.count = npos * impl_->s.hc * impl_->s.dim;
    return impl_->run(c, Init, p);
}

vk::Status StreamOps::rms_norm(vk::Cmd& c, uint64_t x, uint64_t weight, uint32_t width, uint32_t rows, uint64_t out, bool barrier) {
    if (width % 64 || !width) return bad("rms_norm: the width must be a multiple of 64");
    const struct { uint64_t x, w, o; uint32_t width; float eps; } p{x, weight, out, width, impl_->s.norm_eps};
    c.dispatch(impl_->norm, &p, sizeof p, rows);
    if (barrier) c.barrier();
    return {};
}

vk::Status StreamOps::hc_dots(vk::Cmd& c, uint64_t stream, const HcWeights& w, uint32_t npos, uint64_t& dots) {
    if (npos < 1 || npos > 8) return bad("1 to 8 positions");
    const Shape& s = impl_->s;
    const uint32_t width = s.hc * s.dim, rows = (2 + s.hc) * s.hc;
    dots = impl_->dots.address() + uint64_t{impl_->frame} * 8 * 25 * 4;
    impl_->frame = (impl_->frame + 1) % kFrames;
    const struct { uint64_t fn, stream, o; uint32_t width, rows; } a{w.fn, stream, dots, width, rows};
    c.dispatch(impl_->dot, &a, sizeof a, rows + 1, npos);
    return {};
}

vk::Status StreamOps::hc_mix(vk::Cmd& c, uint64_t dots, const HcWeights& w, uint32_t npos, uint64_t pre, uint64_t post, uint64_t comb) {
    const Shape& s = impl_->s;
    struct { uint64_t dots, scale, base, pre, post, comb; uint32_t npos, width, iters; float norm_eps, eps; } b{
        dots, w.scale, w.base, pre, post, comb, npos, s.hc * s.dim, s.sinkhorn_iters, s.norm_eps, s.hc_eps};
    c.dispatch(impl_->coef, &b, 68, 1);
    return {};
}

vk::Status StreamOps::hc_coefficients(vk::Cmd& c, uint64_t stream, const HcWeights& w, uint32_t npos, uint64_t pre, uint64_t post,
                                      uint64_t comb) {
    uint64_t dots = 0;
    if (auto e = hc_dots(c, stream, w, npos, dots); !e.ok()) return e;
    c.barrier();
    if (auto e = hc_mix(c, dots, w, npos, pre, post, comb); !e.ok()) return e;
    c.barrier();
    return {};
}

void StreamOps::set_overlap(bool on) { impl_->overlap = on; }
bool StreamOps::overlap() const { return impl_->overlap; }

vk::Status StreamOps::hc_collapse(vk::Cmd& c, uint64_t stream, uint64_t pre, uint32_t npos, uint64_t out, bool barrier) {
    ElementPush p;
    p.a = stream, p.b = pre, p.o = out, p.count = npos * impl_->s.dim;
    return impl_->run(c, pre ? Collapse : First, p, barrier);
}

vk::Status StreamOps::hc_expand(vk::Cmd& c, uint64_t stream, uint64_t y, uint64_t post, uint64_t comb, uint32_t npos, uint64_t y2) {
    ElementPush p;
    p.a = y, p.b = post, p.c = comb, p.d = y2, p.o = stream, p.count = npos * impl_->s.dim;
    return impl_->run(c, Expand, p);
}

vk::Status StreamOps::mean(vk::Cmd& c, uint64_t stream, uint32_t npos, uint64_t out) {
    ElementPush p;
    p.a = stream, p.o = out, p.count = npos * impl_->s.dim;
    return impl_->run(c, Mean, p);
}

vk::Status StreamOps::engram(vk::Cmd& c, uint64_t stream, uint64_t kv, uint64_t gate_weight, uint32_t npos) {
    const Shape& s = impl_->s;
    struct { uint64_t stream, kv, w; uint32_t dim, hc; float eps; } p{stream, kv, gate_weight, s.dim, s.hc, s.norm_eps};
    c.dispatch(impl_->engram, &p, 36, s.hc, npos);
    c.barrier();
    return {};
}

vk::Status StreamOps::route(vk::Cmd& c, uint64_t logits, uint64_t bias, uint32_t experts, uint32_t npos, uint64_t top, bool barrier) {
    if (experts < kRouteTop || experts > 512) return bad("route: 16 to 512 experts");
    struct { uint64_t logits, bias, o; uint32_t experts; } p{logits, bias, top, experts};
    c.dispatch(impl_->route, &p, 28, npos);
    if (barrier) c.barrier();
    return {};
}

vk::Status StreamOps::swiglu(vk::Cmd& c, uint64_t gate, uint64_t up, uint32_t width, uint32_t rows, float limit, uint64_t out) {
    ElementPush p;
    p.a = gate, p.b = up, p.o = out, p.count = width * rows, p.limit = limit;
    return impl_->run(c, Swiglu, p);
}

vk::Status StreamOps::add(vk::Cmd& c, uint64_t x, uint32_t count, uint64_t y) {
    ElementPush p;
    p.a = x, p.o = y, p.count = count;
    return impl_->run(c, Add, p);
}

}  // namespace eng::gops
