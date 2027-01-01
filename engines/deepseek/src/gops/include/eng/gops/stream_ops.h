#pragma once
#include <cstdint>
#include <memory>

#include "eng/gops/route_entry.h"
#include "vk/kernels.h"

namespace eng::gops {

struct Shape {
    std::uint32_t dim = 5120, hc = 4, experts = 384, sinkhorn_iters = 20;
    float norm_eps = 1e-20f, hc_eps = 1e-6f;
};

// GPU addresses of F32 arrays.
struct HcWeights {
    std::uint64_t fn = 0;                         // [(2 + hc) * hc][hc * dim]
    std::uint64_t scale = 0;                      // [3]
    std::uint64_t base = 0;                       // [(2 + hc) * hc]
};

// Weight-free or small-weight steps on F32 arrays, for npos = 1..8 positions. Addresses are GPU
// addresses, multiples of 4; arrays are tightly packed, position first. Outputs never overlap inputs
// unless stated.
class StreamOps {
public:
    static vk::Result<std::unique_ptr<StreamOps>> create(vk::Kernels& kernels, const Shape& shape);
    ~StreamOps();

    // embedding [npos][dim] -> stream [npos][hc][dim], every copy equal.
    vk::Status init(vk::Cmd& c, std::uint64_t embedding, std::uint32_t npos, std::uint64_t stream);
    // [rows][width]; out may be x. rows is 1..64.
    vk::Status rms_norm(vk::Cmd& c, std::uint64_t x, std::uint64_t weight, std::uint32_t width, std::uint32_t rows, std::uint64_t out, bool barrier = true);
    // pre [npos][hc], post [npos][hc], comb [npos][hc][hc].
    vk::Status hc_coefficients(vk::Cmd& c, std::uint64_t stream, const HcWeights& w, std::uint32_t npos,
                               std::uint64_t pre, std::uint64_t post, std::uint64_t comb);
    // The two halves of hc_coefficients, without a barrier: hc_mix needs one after hc_dots, and its readers one after it.
    // `dots` receives the address that hc_mix takes.
    vk::Status hc_dots(vk::Cmd& c, std::uint64_t stream, const HcWeights& w, std::uint32_t npos, std::uint64_t& dots);
    vk::Status hc_mix(vk::Cmd& c, std::uint64_t dots, const HcWeights& w, std::uint32_t npos,
                      std::uint64_t pre, std::uint64_t post, std::uint64_t comb);
    // Whether the models run independent small steps side by side. Same results either way; off by default (see ROADMAP).
    void set_overlap(bool on);
    bool overlap() const;
    // out [npos][dim]. pre == 0 means the weights (1, 0, 0, 0) for every position.
    vk::Status hc_collapse(vk::Cmd& c, std::uint64_t stream, std::uint64_t pre, std::uint32_t npos, std::uint64_t out, bool barrier = true);
    // In place on stream; y [npos][dim]. y2, if not 0, is added to y first (y itself is left as it was).
    vk::Status hc_expand(vk::Cmd& c, std::uint64_t stream, std::uint64_t y, std::uint64_t post, std::uint64_t comb, std::uint32_t npos,
                         std::uint64_t y2 = 0);
    // Plain mean of the copies, [npos][dim]: what the draft model reads.
    vk::Status mean(vk::Cmd& c, std::uint64_t stream, std::uint32_t npos, std::uint64_t out);
    // kv [npos][hc + 1][dim]: hc keys, then the value. gate_weight [hc][dim]. In place on stream.
    vk::Status engram(vk::Cmd& c, std::uint64_t stream, std::uint64_t kv, std::uint64_t gate_weight, std::uint32_t npos);
    // logits [npos][experts], bias [experts] -> RouteEntry [npos][kRouteTop].
    vk::Status route(vk::Cmd& c, std::uint64_t logits, std::uint64_t bias, std::uint32_t experts, std::uint32_t npos, std::uint64_t top, bool barrier = true);
    // out = silu(min(gate, limit)) * clamp(up, -limit, limit); limit 0 = no clamp. [rows][width].
    vk::Status swiglu(vk::Cmd& c, std::uint64_t gate, std::uint64_t up, std::uint32_t width, std::uint32_t rows, float limit, std::uint64_t out);
    // y += x, count floats.
    vk::Status add(vk::Cmd& c, std::uint64_t x, std::uint32_t count, std::uint64_t y);

private:
    struct Impl;
    explicit StreamOps(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::gops
