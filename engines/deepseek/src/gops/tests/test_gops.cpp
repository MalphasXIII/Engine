// Every step against its CPU reference (eng/model/ops.h, quant::matvec_ref), plus timings.
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>

#include "eng/gops/dense.h"
#include "eng/gops/stream_ops.h"
#include "eng/model/ops.h"
#include "gpu_test.h"

using namespace vkt;
using namespace eng;
using gops::Matrix;

static void stream_tests(Gpu& g, gops::StreamOps& ops, const gops::Shape& sh, Rng& r) {
    const std::size_t dim = sh.dim, hc = 4;
    for (int round = 0; round < 6; ++round)
        for (uint32_t n : {1u, 3u, 4u, 8u}) {
            g.reset();
            Floats s;   // positions of very different sizes
            for (uint32_t p = 0; p < n; ++p) {
                const Floats one = gauss(r, hc * dim, std::pow(10.f, r.uniform(-3, 3)));
                s.insert(s.end(), one.begin(), one.end());
            }
            const uint64_t stream = g.put(s);
            const Floats fn = gauss(r, 24 * hc * dim, .02f), scale = gauss(r, 3), base = gauss(r, 24);
            const gops::HcWeights w{g.addr(g.put(fn)), g.addr(g.put(scale)), g.addr(g.put(base))};
            const uint64_t out = g.space(hc * dim * 8 * 4);
            // coefficients
            Floats pre(n * hc), post(n * hc), comb(n * 16);
            for (uint32_t p = 0; p < n; ++p) {
                const float* x = &s[p * hc * dim];
                double q = 0;
                for (std::size_t i = 0; i < hc * dim; ++i) q += static_cast<double>(x[i]) * x[i];
                const double k = 1 / std::sqrt(q / static_cast<double>(hc * dim) + sh.norm_eps);
                float mix[24];
                for (int m = 0; m < 24; ++m) {
                    double d = 0;
                    for (std::size_t i = 0; i < hc * dim; ++i) d += static_cast<double>(fn[m * hc * dim + i]) * x[i];
                    mix[m] = static_cast<float>(d * k);
                }
                model::hc_coefficients(mix, scale.data(), base.data(), 4, 20, sh.hc_eps, &pre[p * 4], &post[p * 4], &comb[p * 16]);
            }
            const Floats co = g.run([&](Cmd& c) { return ops.hc_coefficients(c, g.addr(stream), w, n, g.addr(out), g.addr(out) + n * 16, g.addr(out) + n * 32); }, out, n * 24);
            check("hc pre", {co.begin(), co.begin() + n * 4}, pre, n, 2e-6, 1e-5);
            check("hc post", {co.begin() + n * 4, co.begin() + n * 8}, post, n, 2e-6, 1e-5);
            for (std::size_t i = 0; i < comb.size(); ++i)
                if (std::fabs(co[n * 8 + i] - comb[i]) > 1e-5) { std::printf("FAIL comb %g %g\n", co[n * 8 + i], comb[i]); ++g_failures; break; }

            Floats e(n * dim), m(n * dim), nrm(n * dim), nw = gauss(r, dim);
            const uint64_t gp = g.put(pre), gq = g.put(post), gc = g.put(comb), gn = g.put(nw);
            const float quarter[4] = {.25f, .25f, .25f, .25f};
            for (uint32_t p = 0; p < n; ++p) {
                model::hc_collapse(&s[p * hc * dim], &pre[p * 4], 4, static_cast<int>(dim), &e[p * dim]);
                model::hc_collapse(&s[p * hc * dim], quarter, 4, static_cast<int>(dim), &m[p * dim]);
                model::rms_norm(&e[p * dim], nw.data(), static_cast<int>(dim), sh.norm_eps, &nrm[p * dim]);
            }
            check("hc_collapse", g.run([&](Cmd& c) { return ops.hc_collapse(c, g.addr(stream), g.addr(gp), n, g.addr(out)); }, out, n * dim), e, n, 1e-6, 1e-5);
            check("mean", g.run([&](Cmd& c) { return ops.mean(c, g.addr(stream), n, g.addr(out)); }, out, n * dim), m, n, 1e-6, 1e-5);
            const Floats f = g.run([&](Cmd& c) { return ops.hc_collapse(c, g.addr(stream), 0, n, g.addr(out)); }, out, n * dim);
            for (uint32_t p = 0; p < n; ++p) CHECK(!std::memcmp(&f[p * dim], &s[p * hc * dim], dim * 4));
            const uint64_t ge = g.put(e);
            check("rms_norm", g.run([&](Cmd& c) { return ops.rms_norm(c, g.addr(ge), g.addr(gn), static_cast<uint32_t>(dim), n, g.addr(out)); }, out, n * dim), nrm, n, 1e-6, 1e-5);
            const Floats in = g.run([&](Cmd& c) { return ops.init(c, g.addr(ge), n, g.addr(out)); }, out, n * hc * dim);
            for (uint32_t p = 0; p < n; ++p)
                for (std::size_t k = 0; k < hc; ++k) CHECK(!std::memcmp(&in[(p * hc + k) * dim], &e[p * dim], dim * 4));
            // expand, engram: in place on a copy of the stream
            Floats x = s;
            const Floats y = gauss(r, n * dim, 3);
            const uint64_t gy = g.put(y);
            for (uint32_t p = 0; p < n; ++p) model::hc_expand(&x[p * hc * dim], &y[p * dim], &post[p * 4], &comb[p * 16], 4, static_cast<int>(dim));
            uint64_t t = g.put(s);
            check("hc_expand", g.run([&](Cmd& c) { return ops.hc_expand(c, g.addr(t), g.addr(gy), g.addr(gq), g.addr(gc), n); }, t, n * hc * dim), x, n, 1e-6, 1e-5);
            x = s;
            const Floats kv = gauss(r, n * 5 * dim), gw = gauss(r, hc * dim, .3f);
            for (uint32_t p = 0; p < n; ++p) model::engram_apply(&x[p * hc * dim], &kv[p * 5 * dim], &kv[(p * 5 + 4) * dim], gw.data(), 4, static_cast<int>(dim), sh.norm_eps);
            const uint64_t gk = g.put(kv), gg = g.put(gw);
            t = g.put(s);
            check("engram", g.run([&](Cmd& c) { return ops.engram(c, g.addr(t), g.addr(gk), g.addr(gg), n); }, t, n * hc * dim), x, n, 2e-6, 1e-5);
            // swiglu, add
            const Floats a = gauss(r, n * 2304, 8), b = gauss(r, n * 2304, 8);
            for (float limit : {0.f, 10.f}) {
                Floats h(a.size());
                for (uint32_t p = 0; p < n; ++p) model::swiglu(&a[p * 2304], &b[p * 2304], 2304, limit, &h[p * 2304]);
                const uint64_t ga = g.put(a), gb = g.put(b);
                check("swiglu", g.run([&](Cmd& c) { return ops.swiglu(c, g.addr(ga), g.addr(gb), 2304, n, limit, g.addr(out)); }, out, a.size()), h, n, 1e-6, 1e-5);
            }
        }
}

static void route_tests(Gpu& g, gops::StreamOps& ops, Rng& r) {
    for (uint32_t experts : {384u, 128u, 16u})
        for (int round = 0; round < 30; ++round) {
            g.reset();
            const uint32_t n = 8;
            Floats l(n * experts), b(experts);
            for (float& v : b) v = round % 3 == 0 ? static_cast<float>(r.bits() % 4) * -.25f : r.normal() * .1f;
            for (float& v : l) v = round % 3 == 0 ? static_cast<float>(r.bits() % 3) : r.uniform(-80, round % 3 == 1 ? 80.f : 0.f);
            const uint64_t gl = g.put(l), gb = g.put(b), out = g.space(n * 16 * 12);
            const Floats o = g.run([&](Cmd& c) { return ops.route(c, g.addr(gl), g.addr(gb), experts, n, g.addr(out)); }, out, n * 48);
            for (uint32_t p = 0; p < n; ++p) {
                std::vector<double> sc(experts), bi(experts);
                std::vector<uint32_t> order(experts);
                for (uint32_t e = 0; e < experts; ++e) {
                    const double x = l[p * experts + e];
                    sc[e] = std::sqrt(std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x))));
                    bi[e] = static_cast<float>(static_cast<float>(sc[e]) + b[e]);
                    order[e] = e;
                }
                std::stable_sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) { return bi[x] > bi[y]; });
                for (uint32_t k = 0; k < 16; ++k) {
                    gops::RouteEntry e;
                    std::memcpy(&e, &o[(p * 16 + k) * 3], 12);
                    const bool same = e.expert == order[k] || (e.expert < experts && std::fabs(bi[e.expert] - bi[order[k]]) < 1e-6 && round % 3 != 0);
                    if (!same) std::printf("FAIL route %u rank %u: %u, expected %u\n", experts, k, e.expert, order[k]), ++g_failures;
                    if (e.expert < experts && std::fabs(e.score - sc[e.expert]) > 1e-6 * sc[e.expert])
                        std::printf("FAIL route score %.9g, expected %.9g\n", e.score, sc[e.expert]), ++g_failures;
                    if (g_failures > 20) return;
                }
            }
        }
}

static void reference_values(Gpu& g, gops::StreamOps& ops) {   // docs/contracts/reference_values.txt
    g.reset();
    const Floats logits = {-3, -1, 0, .5f, 1, 2, 4, 30, -60, -60, -60, -60, -60, -60, -60, -60}, bias = {2.5f, 0, 0, .6f, 0, 0, -.5f, -9, -9, -9, -9, -9, -9, -9, -9, -9};
    const uint64_t a = g.put(logits), b = g.put(bias), out = g.space(16 * 12);
    const Floats o = g.run([&](Cmd& c) { return ops.route(c, g.addr(a), g.addr(b), 16, 1, g.addr(out)); }, out, 48);
    const uint32_t want[3] = {0, 3, 6};
    const float weight[3] = {.10294123f, .460918754f, .936140001f};
    gops::RouteEntry e[3];
    std::memcpy(e, o.data(), 36);
    const float sum = e[0].score + e[1].score + e[2].score;
    for (int i = 0; i < 3; ++i) { CHECK(e[i].expert == want[i]); CHECK(std::fabs(1.5f * e[i].score / sum - weight[i]) < 1e-6f); }
}

static void dense_tests(Gpu& g, Kernels& k, Rng& r) {
    auto run = must(gops::DenseRunner::create(k, {24, 8ull << 20, 2}), "dense");
    struct Case { WType t; uint32_t cols, rows; };
    const Case cases[] = {{WType::Q8_0, 5120, 1280}, {WType::Q8_0, 5120, 512}, {WType::Q5_K, 1280, 2048}, {WType::Q5_K, 4096, 1024}, {WType::Q5_K, 8192, 512},
                          {WType::Q5_K, 5120, 2304}, {WType::Q5_K, 2304, 5120}, {WType::BF16, 5120, 384}, {WType::BF16, 512, 128}, {WType::BF16, 1280, 4096}, {WType::BF16, 5120, 32}};
    for (uint32_t n : {1u, 4u, 8u})
        for (bool shared : {false, true}) {
            g.reset();
            run->begin();
            std::vector<gops::DenseRunner::Step> steps;
            std::vector<Floats> want;
            std::vector<uint64_t> outs;
            const uint32_t stride = shared ? 8448 : 0;
            const Floats common = gauss(r, 8 * 8448);
            const uint64_t gx = g.put(common);
            uint64_t begin = 0;
            for (const Case& c : cases) {
                std::vector<uint8_t> w(wtype_row_bytes(c.t, c.cols) * c.rows);
                random_weights(c.t, w.data(), w.size(), r);
                const Floats own = shared ? Floats{} : gauss(r, n * c.cols);
                const uint64_t x = shared ? gx : g.put(own), y = g.space(uint64_t{n} * c.rows * 4);
                if (!begin) begin = y;
                steps.push_back({{g.addr(g.put(w)), c.t, c.rows, c.cols}, g.addr(x), g.addr(y), stride});
                Floats ref(n * c.rows);
                for (uint32_t p = 0; p < n; ++p)
                    quant::matvec_ref(qtype(c.t), w.data(), c.rows, c.cols, shared ? &common[p * stride] : &own[p * c.cols], &ref[p * c.rows]);
                want.push_back(std::move(ref));
                outs.push_back(y);
            }
            for (std::size_t i = 0; i < steps.size(); ++i) {
                const Floats o = g.run([&](Cmd& c) { if (i == 0) return run->record(c, Act::F32, n, steps); c.barrier(); return Status{}; }, outs[i], want[i].size());
                check("dense f32", o, want[i], n, 3e-6, 2e-5);   // F32 sums of up to 8192 terms: 2.0e-6 measured
            }
            // Beyond the limits: refused, nothing recorded.
            must(g.cmd.begin(), "begin");
            CHECK(!run->record(g.cmd, Act::F32, n, std::vector<gops::DenseRunner::Step>(20, steps[0])).ok());
            must(g.cmd.end(), "end");
        }
}

static void times(Gpu& g, gops::StreamOps& ops, Rng& r) {
    std::printf("%-18s %8s %8s %8s  microseconds\n", "", "1", "4", "8");
    g.reset();
    const uint64_t s = g.put(gauss(r, 8 * 20480)), fn = g.put(gauss(r, 24 * 20480)), sm = g.put(gauss(r, 40000)), o = g.space(8 * 25600 * 4);
    const auto line = [&](const char* name, const std::function<Status(Cmd&, uint32_t)>& f) {
        std::printf("%-18s", name);
        for (uint32_t n : {1u, 4u, 8u}) {
            double best = 1;
            for (int i = 0; i < 10; ++i) { g.run([&](Cmd& c) { return f(c, n); }, o, 8 * 20480); best = std::min(best, g.time); }
            std::printf(" %8.1f", best * 1e6);
        }
        std::printf("\n");
    };
    const uint64_t S = g.addr(s), M = g.addr(sm), O = g.addr(o);
    line("hc_coefficients", [&](Cmd& c, uint32_t n) { return ops.hc_coefficients(c, S, {g.addr(fn), M, M}, n, O, O + 256, O + 512); });
    line("hc_expand", [&](Cmd& c, uint32_t n) { return ops.hc_expand(c, O, S, M, M, n); });
    line("hc_collapse", [&](Cmd& c, uint32_t n) { return ops.hc_collapse(c, S, M, n, O); });
    line("rms_norm", [&](Cmd& c, uint32_t n) { return ops.rms_norm(c, S, M, 5120, n, O); });
    line("engram", [&](Cmd& c, uint32_t n) { return ops.engram(c, O, S, M, n); });
    line("route", [&](Cmd& c, uint32_t n) { return ops.route(c, S, M, 384, n, O); });
    line("swiglu", [&](Cmd& c, uint32_t n) { return ops.swiglu(c, S, S, 2304, n, 10, O); });
}

int main(int argc, char** argv) {
    const Args args(argc, argv);
    auto dev = must(Device::create(device_options(args)), "device");
    auto k = must(Kernels::create(*dev), "kernels");
    const gops::Shape shape;
    {
        auto ops = must(gops::StreamOps::create(*k, shape), "stream ops");
        Gpu g(*dev);
        Rng r(14);
        stream_tests(g, *ops, shape, r);
        route_tests(g, *ops, r);
        reference_values(g, *ops);
        dense_tests(g, *k, r);
        if (!args.validation) times(g, *ops, r);
    }
    return finish(*dev, args);
}
