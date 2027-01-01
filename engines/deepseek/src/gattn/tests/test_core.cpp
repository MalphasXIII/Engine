// Roundings, rotation tables, exact choice of groups and AttentionCore, each against a CPU version.
#include <algorithm>
#include <cmath>

#include "eng/gattn/attention.h"
#include "gpu_test.h"
#include "internal.h"

using namespace vkt;
using namespace eng;
using namespace eng::gattn;

static float fp4_decode(uint32_t c) {
    static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
static float e4m3_decode(uint32_t c) {
    return c < 8 ? std::ldexp(static_cast<float>(c), -9) : std::ldexp(1 + static_cast<float>(c & 7) / 8, static_cast<int>(c >> 3) - 7);
}

static void roundings(Gpu& g, Rng& r) {
    Pipeline p[kRowKinds];
    for (uint32_t k = 0; k < kRowKinds; ++k) must(make_pipeline(g.dev, p[k], spirv_row_quant, kRowQuantPush, "row_quant", {{0, k}}), "pipeline");
    Floats one(8 * 64);
    for (std::size_t i = 0; i < one.size(); i += 2) one[i] = 1;      // no rotation
    std::size_t total = 0, wrong[4] = {};
    for (int round = 0; round < 25; ++round)
        for (uint32_t kind = 0; kind < kRowKinds; ++kind) {
            g.reset();
            const uint32_t width = kind <= kKv ? 512 : 128, rows = 8;
            Floats x(width * rows);
            for (std::size_t i = 0; i < x.size(); i += 16) {
                const float scale = round == 0 ? 0 : std::pow(10.f, r.uniform(-9, 9));
                for (int j = 0; j < 16; ++j)
                    x[i + j] = round % 5 == 1 ? static_cast<float>(static_cast<int>(r.bits() % 49) - 24) * .25f    // ties
                                              : (r.bits() % 10 == 0 ? 0 : r.normal() * scale);
            }
            Floats want = x;
            const int n = static_cast<int>(x.size());
            if (kind == kFp8) model::act_quant_fp8(want.data(), n);
            else if (kind == kKv) model::act_quant_fp4_e4m3(want.data(), n);
            else model::act_quant_fp4_pow2(want.data(), n);
            const uint32_t bytes = kind == kFp8 ? 2048 : kind == kKv ? kKvBytes : kind == kKey ? kKeyBytes : kQueryBytes;
            const uint64_t src = g.put(x), rope = g.put(one), dst = g.space(rows * bytes);
            const RowQuantPush push{g.addr(src), g.addr(dst), g.addr(rope), 6, rows, 1};
            const auto run = [&](Cmd& c) { c.dispatch(p[kind], &push, kRowQuantPush, kind <= kKv ? 8 : 1, rows); c.barrier(); return Status{}; };
            const Floats back = g.run(run, src, x.size());
            const Floats packed = g.run([](Cmd& c) { c.barrier(); return Status{}; }, dst, rows * bytes / 4);
            total += x.size();
            for (uint32_t row = 0; row < rows; ++row) {
                const auto* w = reinterpret_cast<const uint32_t*>(&packed[(row + 6) % rows * (bytes / 4)]);
                for (uint32_t i = 0; i < width; ++i) {
                    const float v = back[row * width + i];
                    if (v != want[row * width + i]) ++wrong[kind];
                    float d = 0;
                    if (kind == kFp8) std::memcpy(&d, w + i, 4);
                    if (kind == kKv) d = fp4_decode(w[i / 8] >> (4 * (i % 8)) & 15) * e4m3_decode(w[64 + i / 64] >> (8 * (i / 16 % 4)) & 255);
                    if (kind == kKey) d = std::ldexp(fp4_decode(w[i / 8] >> (4 * (i % 8)) & 15), static_cast<int8_t>(w[16] >> (8 * (i / 32))));
                    if (kind == kQuery) {
                        float s;
                        std::memcpy(&s, w + 32 + i / 32, 4);
                        d = static_cast<float>(static_cast<int8_t>(w[i / 4] >> (8 * (i % 4)))) * .5f * s;
                    }
                    CHECK(d == v);
                    if (g_failures > 10) return;
                }
            }
        }
    std::printf("roundings: %zu values, different from ops.cpp: fp8 %zu, fp4 e4m3 %zu, keys %zu, queries %zu\n", total, wrong[0], wrong[1], wrong[2], wrong[3]);
    for (std::size_t w : wrong) CHECK(w * 2000 <= total / 4);

    const Floats in = {0.109342478f, 0.622688532f, 1.10074794f, 0.999685526f, 0.0769242272f, -0.226387426f, -0.723372281f, -0.980634689f, -0.553337455f, 0.576351523f, 0.314661562f, 0.732125103f, 0.735895872f, 0.0366676301f, -1.15638065f, -0.362946391f, -0.647834599f, -0.397634506f, 0.484662175f, 1.58944941f, 0.365105629f, 0.481213003f, 0.00883913413f, -0.944397867f, -1.82052028f, -0.320864797f, -0.253435671f, 0.381079584f, 1.28411329f, 1.82022738f, 0.235846356f, -0.00654996885f};
    const Floats kv = {0.09375f, 0.5625f, 1.125f, 1.125f, 0.09375f, -0.1875f, -0.75f, -1.125f, -0.5625f, 0.5625f, 0.28125f, 0.75f, 0.75f, 0, -1.125f, -0.375f, -0.625f, -0.46875f, 0.46875f, 1.875f, 0.3125f, 0.46875f, 0, -0.9375f, -1.875f, -0.3125f, -0.3125f, 0.3125f, 1.25f, 1.875f, 0.3125f, 0};
    g.reset();
    Floats x(512);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = in[i % 32];
    const uint64_t src = g.put(x), rope = g.put(one), dst = g.space(288);
    const RowQuantPush push{g.addr(src), g.addr(dst), g.addr(rope), 0, 1, 1};
    const Floats o = g.run([&](Cmd& c) { c.dispatch(p[kKv], &push, kRowQuantPush, 8, 1); c.barrier(); return Status{}; }, src, 512);
    for (std::size_t i = 0; i < 512; ++i) CHECK(o[i] == kv[i % 32]);
}

static void rope_tables() {
    const model::Rope ropes[2] = {{64, 10000, 0, 1, 0, 0}, {64, 160000, 65536, 16, 32, 1}};
    for (const auto& rope : ropes)
        for (std::int64_t p : {0, 1, 5, 127, 4096, 99999, 100000, 1000000}) {
            float t[128];
            rope_table(rope, p, 2, t);
            for (int i = 0; i < 2; ++i) {
                float x[64];
                for (int k = 0; k < 32; ++k) x[2 * k] = 1, x[2 * k + 1] = 0;
                rope.apply(x, p + i);
                CHECK(!std::memcmp(x, t + 64 * i, sizeof x));
            }
        }
}

static uint32_t sort_key(float f) {
    uint32_t b;
    f = f == 0 ? 0 : f;
    std::memcpy(&b, &f, 4);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

static void selection(Gpu& g, Rng& r) {
    constexpr uint32_t kMax = 200000 / 1024 * 1024 + 1024;
    TopK topk;
    must(topk.create(g.dev, kMax), "topk");
    double worst = 0;
    for (uint32_t n : {1u, 511u, 512u, 513u, 2048u, 5000u, 200000u})
        for (int kind = 0; kind < 6; ++kind)
            for (uint32_t k : {512u, 2048u, 5u}) {
                if (k == 5 && kind > 2) continue;
                g.reset();
                const uint32_t npos = n > 10000 ? 4 : 8, stride = (n + 1023) / 1024 * 1024;
                std::vector<uint32_t> keys(npos * stride, 0);
                std::vector<Floats> scores;
                for (uint32_t p = 0; p < npos; ++p) {
                    Floats s(n);
                    for (float& v : s) switch (kind) {
                        case 0: v = r.normal(); break;
                        case 1: v = 1.5f; break;
                        case 2: v = static_cast<float>(r.bits() % 7) - 3; break;
                        case 3: v = -std::fabs(r.normal()) * 1e-3f; break;
                        case 4: v = r.bits() % 3 ? -INFINITY : r.normal(); break;
                        default: v = 1 + static_cast<float>(r.bits() % 300) * 0x1p-23f;
                    }
                    for (uint32_t i = 0; i < n; ++i) keys[p * stride + i] = s[i] == -INFINITY ? 0 : sort_key(s[i]);
                    scores.push_back(std::move(s));
                }
                const uint64_t gk = g.put(keys), out = g.space(npos * 2048 * 4 + 64);
                TopK::Call a;
                a.keys = g.addr(gk), a.n = n, a.stride = stride, a.npos = npos, a.k = k, a.id_stride = 2048;
                a.counts = g.addr(out), a.ids = g.addr(out) + 64;
                const Floats o = g.run([&](Cmd& c) { topk.record(c, a); return Status{}; }, out, npos * 2048 + 16);
                if (n == 200000 && k == 512) worst = std::max(worst, g.time);
                const auto* v = reinterpret_cast<const uint32_t*>(o.data());
                for (uint32_t p = 0; p < npos; ++p) {
                    const auto want = model::select_top_k(scores[p], static_cast<int>(k));
                    CHECK(v[p] == want.size());
                    bool same = v[p] == want.size();
                    for (std::size_t i = 0; same && i < want.size(); ++i) same = v[16 + p * 2048 + i] == static_cast<uint32_t>(want[i]);
                    if (!same) std::printf("selection n %u kind %d k %u position %u\n", n, kind, k, p);
                    CHECK(same);
                }
                if (g_failures > 10) return;
            }
    std::printf("choice of 512 among 200000 for 4 positions, scores given: %.0f us\n", worst * 1e6);
}

static void core(Gpu& g, Kernels& k, Rng& r) {
    auto core = must(AttentionCore::create(k), "core");
    const model::Rope rope(64, 160000, 65536, 16, 32, 1);
    constexpr uint32_t kRing = 160, kGroups = 700;
    for (uint32_t n : {1u, 4u, 8u})
        for (uint32_t window : {1u, 5u, 128u})
            for (int variant = 0; variant < 4; ++variant) {      // bit 0: groups, bit 1: extra rows
                g.reset();
                const uint32_t extra = variant & 2 ? 5 : 0;
                const std::int64_t first = 1000 + static_cast<std::int64_t>(r.bits() % 500);
                Floats q = gauss(r, n * 64 * 512, 2), ring = gauss(r, kRing * 512), more = gauss(r, 5 * 512), sink = gauss(r, 64, 3), table(n * 64);
                for (int h = 0; h < 64; h += 7) sink[h] = 60;    // dominant
                rope_table(rope, first, n, table.data());
                std::vector<uint32_t> ranges, ids(n * 512), counts(n), packed(kGroups * 72);
                for (uint32_t& w : packed) w = static_cast<uint32_t>(r.bits());
                for (uint32_t i = 0; i < kGroups; ++i)
                    for (int j = 64; j < 72; ++j) packed[i * 72 + j] = 0x38393a36u;       // scales around 1
                for (uint32_t p = 0; p < n; ++p) {
                    ranges.push_back(static_cast<uint32_t>(first + p + 1 - window)), ranges.push_back(window);
                    counts[p] = p % 3 == 0 ? 512 : static_cast<uint32_t>(r.bits() % 512);
                    std::vector<uint32_t> all(kGroups);
                    for (uint32_t i = 0; i < kGroups; ++i) all[i] = i;
                    std::shuffle(all.begin(), all.end(), r.g);
                    std::sort(all.begin(), all.begin() + counts[p]);
                    std::copy_n(all.begin(), 512, &ids[p * 512]);
                }
                Selection sel;
                const uint64_t gq = g.put(q), out = g.space(q.size() * 4);
                sel.groups = g.addr(g.put(packed)), sel.ids = g.addr(g.put(ids)), sel.counts = g.addr(g.put(counts));
                CoreCall a;
                a.npos = n, a.q = g.addr(gq), a.rope = g.addr(g.put(table)), a.sink = g.addr(g.put(sink)), a.ring = g.addr(g.put(ring)), a.ring_rows = kRing;
                a.ranges = g.addr(g.put(ranges)), a.extra = extra ? g.addr(g.put(more)) : 0, a.extra_rows = extra, a.out = g.addr(out);
                if (variant & 1) a.selection = &sel;
                const Floats o = g.run([&](Cmd& c) { return core->record(c, a); }, out, q.size());
                Floats want(q.size());
                for (uint32_t p = 0; p < n; ++p) {
                    std::vector<Floats> rows;
                    for (uint32_t i = 0; i < window; ++i) { const float* s = &ring[(ranges[2 * p] + i) % kRing * 512]; rows.emplace_back(s, s + 512); }
                    for (uint32_t i = 0; i < extra; ++i) rows.emplace_back(&more[i * 512], &more[i * 512] + 512);
                    if (variant & 1)
                        for (uint32_t i = 0; i < counts[p]; ++i) {
                            const uint32_t* w = &packed[ids[p * 512 + i] * 72];
                            Floats v(512);
                            for (int e = 0; e < 512; ++e) v[e] = fp4_decode(w[e / 8] >> (4 * (e % 8)) & 15) * e4m3_decode(w[64 + e / 64] >> (8 * (e / 16 % 4)) & 255);
                            rows.push_back(std::move(v));
                        }
                    for (int h = 0; h < 64; ++h) {
                        float* qh = &q[(p * 64 + h) * 512];
                        rope.apply(qh + 448, first + p);
                        std::vector<double> s;
                        double top = sink[h];
                        for (const auto& row : rows) {
                            double d = 0;
                            for (int e = 0; e < 512; ++e) d += static_cast<double>(qh[e]) * row[e];
                            s.push_back(d / std::sqrt(512.0));
                            top = std::max(top, s.back());
                        }
                        double total = std::exp(sink[h] - top);
                        std::vector<double> sum(512);
                        for (std::size_t i = 0; i < rows.size(); ++i) {
                            const double w = std::exp(s[i] - top);
                            total += w;
                            for (int e = 0; e < 512; ++e) sum[e] += w * rows[i][e];
                        }
                        float* oh = &want[(p * 64 + h) * 512];
                        for (int e = 0; e < 512; ++e) oh[e] = static_cast<float>(sum[e] / total);
                        rope.apply(oh + 448, first + p, true);
                    }
                }
                check("attention core", o, want, n, 1e-5, 1e-4);
            }
}

static void times(Gpu& g, Kernels& k, Rng& r) {
    auto core = must(AttentionCore::create(k), "core");
    g.reset();
    const uint64_t q = g.put(gauss(r, 8 * 64 * 512)), ring = g.put(gauss(r, 160 * 512)), small = g.put(gauss(r, 1024)), out = g.space(8 * 64 * 2048);
    std::vector<uint32_t> ranges, ids, counts(8, 512), groups(40000 * 72, 0x35353535);
    for (int p = 0; p < 8; ++p) { ranges.push_back(1000), ranges.push_back(128); for (uint32_t i = 0; i < 512; ++i) ids.push_back(i * 77); }
    Selection sel{g.addr(g.put(groups)), g.addr(g.put(ids)), g.addr(g.put(counts))};
    CoreCall a;
    a.q = g.addr(q), a.rope = a.sink = g.addr(small), a.ring = g.addr(ring), a.ring_rows = 160, a.ranges = g.addr(g.put(ranges)), a.out = g.addr(out);
    for (const Selection* s : {static_cast<const Selection*>(nullptr), static_cast<const Selection*>(&sel)})
        for (uint32_t n : {1u, 4u, 8u}) {
            a.npos = n, a.selection = s;
            double best = 1;
            for (int i = 0; i < 10; ++i) { g.run([&](Cmd& c) { return core->record(c, a); }, out, 64 * 512 * 8); best = std::min(best, g.time); }
            std::printf("core, %s, %u positions: %.0f us\n", s ? "128 + 512 rows" : "128 rows", n, best * 1e6);
        }
}

int main(int argc, char** argv) {
    const Args args(argc, argv);
    auto dev = must(Device::create(device_options(args)), "device");
    {
        auto k = must(Kernels::create(*dev), "kernels");
        Gpu g(*dev);
        Rng r(15);
        rope_tables();
        roundings(g, r);
        selection(g, r);
        core(g, *k, r);
        if (!args.validation) times(g, *k, r);
    }
    return finish(*dev, args);
}
