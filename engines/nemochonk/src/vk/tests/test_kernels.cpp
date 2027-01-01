// Every GPU kernel against the scalar decoders of eng_quant.
//
// The GPU result for an approximated activation (I8, F16) is compared with the exact product of
// the decoded weights and the same approximated activation, so that a kernel error is not hidden
// behind the approximation. Errors are relative to sum |w x|, the natural scale of a dot product.
//
// --gguf FILE OFFSET_GATE OFFSET_UP OFFSET_DOWN: also runs one Q1_0 expert read from a real file.
#include <algorithm>
#include <cmath>
#include <fstream>

#include "util.h"
#include "vk/transfer.h"

using namespace vkt;

namespace {

struct Env {
    Device& d;
    Kernels& k;
    Transfers& t;

    Buffer gpu(const void* p, uint64_t n) {
        Buffer b = must(d.buffer(n, Memory::Device, "test"), "buffer");
        if (p) { must(t.upload(b, 0, p, n), "upload"); must(d.wait(must(t.flush(), "flush")), "wait"); }
        return b;
    }
    template <class F> void run(F&& record) {
        Cmd c = must(d.cmd(0), "cmd");
        must(c.begin(), "begin");
        record(c);
        c.barrier();
        must(c.end(), "end");
        must(d.wait(must(d.submit(0, c), "submit")), "wait");
    }
};

float half_round(float x) {   // nearest binary16, for |x| <= 1
    if (std::fabs(x) < 0x1p-14f) return std::nearbyint(x * 0x1p24f) * 0x1p-24f;
    int e;
    const float m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(m * 2048.0f) / 2048.0f, e);
}

// What the GPU sees of x under this representation.
std::vector<float> approximate(Act a, const float* x, int64_t n) {
    std::vector<float> v(x, x + n);
    if (a == Act::F32) return v;
    if (a == Act::F16) {
        for (int64_t g = 0; g < n; g += 64) {
            float peak = 0;
            for (int64_t i = g; i < g + 64; ++i) peak = std::max(peak, std::fabs(x[i]));
            for (int64_t i = g; i < g + 64; ++i) v[i] = peak > 0 ? half_round(x[i] / peak) * peak : 0;
        }
        return v;
    }
    // Written here and not taken from eng_quant, whose groups have another size (128).
    for (int64_t g = 0; g < n; g += 64) {
        float peak = 0;
        for (int64_t i = g; i < g + 64; ++i) peak = std::max(peak, std::fabs(x[i]));
        const float scale = peak / 127.0f;
        for (int64_t i = g; i < g + 64; ++i) v[i] = scale > 0 ? scale * std::clamp(std::nearbyint(x[i] / scale), -127.0f, 127.0f) : 0;
    }
    return v;
}

struct Reference {
    std::vector<double> y, mag;   // [vector][row]
};
Reference reference(WType t, const uint8_t* w, int64_t rows, int64_t cols, const std::vector<std::vector<float>>& x) {
    Reference r;
    r.y.assign(x.size() * rows, 0);
    r.mag.assign(x.size() * rows, 0);
    std::vector<float> row(cols);
    const int64_t stride = eng::quant::row_bytes(qtype(t), cols);
    for (int64_t i = 0; i < rows; ++i) {
        eng::quant::decode_row(qtype(t), w + i * stride, row.data(), cols);
        for (size_t v = 0; v < x.size(); ++v) {
            double s = 0, m = 0;
            for (int64_t c = 0; c < cols; ++c) { const double p = double{row[c]} * x[v][c]; s += p; m += std::fabs(p); }
            r.y[v * rows + i] = s;
            r.mag[v * rows + i] = m;
        }
    }
    return r;
}

// F16 adds up to 64 products of a group in binary16, each addition rounding at 2^-12 relative:
// 64 random roundings of a sum near its largest term give about 8 * 2^-11 = 4e-3 at most.
// I8 sums are exact integers, only scales and the sum over groups are float.
double tolerance(Act a) { return a == Act::F16 ? 4e-3 : 2e-6; }

std::vector<float> random_x(int64_t n, uint32_t nvec, Rng& r) {
    std::vector<float> x(n * nvec);
    for (auto& v : x) v = r.normal() * 0.7f;
    for (uint32_t v = 0; v < nvec; ++v) x[v * n + r.bits() % n] *= 60.0f;                    // outlier
    std::fill_n(x.begin() + 64, 64, 0.0f);                                                   // empty group
    return x;
}

double g_worst[4] = {};
uint64_t g_act_values = 0, g_act_ties = 0;

// Reads the int8 records the GPU made of x and checks them against the CPU's: a value may differ by
// one step only when x / scale is a rounding tie up to float division error. Returns scale * a as
// the GPU has them, so that the kernels are judged on their real input.
std::vector<std::vector<float>> gpu_int8(Env& e, Act a, const Buffer& rec, const std::vector<float>& x, uint32_t n, uint32_t nvec) {
    constexpr uint32_t kDwords = 24;
    std::vector<uint32_t> r(uint64_t{n} / 64 * nvec * kDwords);
    must(e.t.download(r.data(), rec, 0, r.size() * 4), "download");
    std::vector<std::vector<float>> out(nvec, std::vector<float>(n));
    uint64_t bad = 0;
    for (uint32_t v = 0; v < nvec; ++v)
        for (uint32_t g = 0; g < n / 64; ++g) {
            const uint32_t* p = r.data() + (uint64_t{g} * nvec + v) * kDwords;
            const float* in = x.data() + uint64_t{v} * n + g * 64;
            float scale, peak = 0;
            std::memcpy(&scale, p + 16, 4);
            for (int i = 0; i < 64; ++i) peak = std::max(peak, std::fabs(in[i]));
            if (std::fabs(scale - peak / 127.0f) > 1e-6f * scale) ++bad;
            for (uint32_t i = 0; i < 64; ++i) {
                const uint32_t dword = a == Act::I8 ? i / 4 : i / 32 * 8 + i % 8, lane = a == Act::I8 ? i % 4 : i % 32 / 8;
                const int q = static_cast<int8_t>(p[dword] >> (8 * lane));
                out[v][g * 64 + i] = scale * static_cast<float>(q);
                ++g_act_values;
                const double exact = peak > 0 ? in[i] / (double{peak} / 127.0) : 0.0;
                if (q == static_cast<int>(std::nearbyint(exact))) continue;
                ++g_act_ties;
                if (std::fabs(std::fabs(exact - q) - 0.5) > 5e-5) ++bad;
            }
        }
    if (bad) { std::printf("FAIL %s activation records: %llu wrong\n", act_name(a), static_cast<unsigned long long>(bad)); ++g_failures; }
    return out;
}

void test_matvec(Env& e, WType t, uint32_t rows, uint32_t cols, uint64_t seed) {
    Rng r(seed);
    constexpr uint32_t kVec = 8, kMats = 2;
    CHECK(wtype_row_bytes(t, cols) == static_cast<uint64_t>(eng::quant::row_bytes(qtype(t), cols)));
    const uint64_t bytes = wtype_row_bytes(t, cols) * rows, stride = (bytes + 4 + 3) & ~3ull;   // starts at 4 mod 8 or so
    std::vector<uint8_t> w(stride * kMats);
    for (uint32_t m = 0; m < kMats; ++m) random_weights(t, w.data() + m * stride, bytes, r);
    const std::vector<float> x = random_x(cols, kVec, r);
    const Buffer gw = e.gpu(w.data(), w.size()), gx = e.gpu(x.data(), x.size() * 4);
    const Buffer rec = e.gpu(nullptr, act_bytes(Act::F32, cols, kVec)), y = e.gpu(nullptr, uint64_t{kMats} * kVec * rows * 4);
    const Buffer jobs = must(e.d.buffer(kMats * sizeof(GpuJob), Memory::Upload, "jobs"), "jobs");
    const uint32_t slots = 0x25170634u;   // a permutation: slot v reads vector (slots >> 4v) & 15

    for (Act a : {Act::I8, Act::F32, Act::F16, Act::I8Planar}) {
        if (!e.k.matvec_pipeline({t, a, 1}).ok()) { CHECK(t == WType::BF16 || t == WType::F32 || a == Act::I8Planar); continue; }
        std::vector<std::vector<float>> ax(kVec);
        if (a == Act::I8 || a == Act::I8Planar) {
            e.run([&](Cmd& c) { must(e.k.record_act(c, a, gx.address(), cols, cols, kVec, rec.address()), "act"); });
            const auto q = gpu_int8(e, a, rec, x, cols, kVec);
            for (uint32_t v = 0; v < kVec; ++v) ax[v] = q[(slots >> (4 * v)) & 15];
        } else for (uint32_t v = 0; v < kVec; ++v) ax[v] = approximate(a, x.data() + ((slots >> (4 * v)) & 15) * cols, cols);
        Reference ref[kMats];
        for (uint32_t m = 0; m < kMats; ++m) ref[m] = reference(t, w.data() + m * stride, rows, cols, ax);
        for (uint32_t batch : {1u, 3u, 8u})
            for (uint32_t sg : {64u, 32u})
                for (bool compact : {false, true}) {
                    if (compact && t != WType::IQ1_S && t != WType::IQ1_M) continue;
                    GpuJob j[kMats];
                    for (uint32_t m = 0; m < kMats; ++m)
                        j[m] = matvec_job(t, gw.address() + m * stride, rows, cols, rec.address(), kVec, y.address() + uint64_t{m} * kVec * rows * 4, slots);
                    std::memcpy(jobs.mapped(), j, sizeof j);
                    e.run([&](Cmd& c) {
                        c.fill(y, 0, y.size(), 0x7fc00000u);
                        must(e.k.record_act(c, a, gx.address(), cols, cols, kVec, rec.address()), "act");
                        c.barrier();
                        must(e.k.record_matvec(c, {t, a, batch, sg, compact}, jobs.address(), kMats, rows), "matvec");
                    });
                    std::vector<float> got(uint64_t{kMats} * kVec * rows);
                    must(e.t.download(got.data(), y, 0, got.size() * 4), "download");
                    double worst = 0;
                    bool finite = true;
                    for (uint32_t m = 0; m < kMats; ++m)
                        for (uint32_t i = 0; i < batch * rows; ++i) {
                            const double g = got[uint64_t{m} * kVec * rows + i];
                            finite &= std::isfinite(g);
                            worst = std::max(worst, std::fabs(g - ref[m].y[i]) / (ref[m].mag[i] + 1e-30));
                        }
                    g_worst[static_cast<int>(a)] = std::max(g_worst[static_cast<int>(a)], worst);
                    if (!finite || worst > tolerance(a)) {
                        std::printf("FAIL %s %ux%u %s batch %u sg %u compact %d: error %.3g\n", wtype_name(t), cols, rows, act_name(a), batch, sg, compact, worst);
                        ++g_failures;
                    }
                }
    }
    std::printf("matvec %-7s %u -> %u done\n", wtype_name(t), cols, rows);
}

// CPU version of a layer's experts, in double precision, with the activation approximations of `a`.
struct HostExpert { const uint8_t *gate, *up, *down; ExpertUse use; };
void host_experts(WType tg, WType tu, WType td, Act a, const std::vector<HostExpert>& ex, const std::vector<float>& x, uint32_t npos,
                  uint32_t n, uint32_t f, std::vector<double>& out, std::vector<double>& mag) {
    out.assign(uint64_t{npos} * n, 0);
    mag.assign(uint64_t{npos} * n, 0);
    for (const HostExpert& e : ex)
        for (uint32_t v = 0; v < e.use.count; ++v) {
            const uint32_t pos = e.use.pos[v];
            const std::vector<std::vector<float>> ax{approximate(a, x.data() + uint64_t{pos} * n, n)};
            const Reference g = reference(tg, e.gate, f, n, ax), u = reference(tu, e.up, f, n, ax);
            std::vector<float> h(f);
            for (uint32_t i = 0; i < f; ++i) {
                const double gc = std::min(g.y[i], 10.0), uc = std::clamp(u.y[i], -10.0, 10.0);
                h[i] = static_cast<float>(gc / (1.0 + std::exp(-gc)) * uc);
            }
            const Reference d = reference(td, e.down, n, f, {approximate(a, h.data(), f)});
            for (uint32_t i = 0; i < n; ++i) {
                out[uint64_t{pos} * n + i] += double{e.use.weight[v]} * d.y[i];
                mag[uint64_t{pos} * n + i] += std::fabs(double{e.use.weight[v]}) * d.mag[i];
            }
        }
}

void run_experts(Env& e, ExpertRunner& run, const char* what, WType tg, WType tu, WType td, const std::vector<HostExpert>& host, const std::vector<float>& x,
                 uint32_t npos, uint32_t n, uint32_t f, double limit_scale = 1) {
    std::vector<Buffer> keep;
    std::vector<ExpertUse> uses;
    for (const HostExpert& h : host) {
        ExpertUse u = h.use;
        keep.push_back(e.gpu(h.gate, wtype_row_bytes(tg, n) * f)); u.gate = keep.back().address();
        keep.push_back(e.gpu(h.up, wtype_row_bytes(tu, n) * f)); u.up = keep.back().address();
        keep.push_back(e.gpu(h.down, wtype_row_bytes(td, f) * n)); u.down = keep.back().address();
        uses.push_back(u);
    }
    const Buffer gx = e.gpu(x.data(), x.size() * 4), out = e.gpu(nullptr, uint64_t{npos} * n * 4);
    for (Act a : {Act::F32, Act::I8, Act::F16}) {
        std::vector<double> ref, mag;
        host_experts(tg, tu, td, a, host, x, npos, n, f, ref, mag);
        for (bool add : {false, true}) {
            e.run([&](Cmd& c) {
                c.fill(out, 0, out.size(), 0x3f800000u);   // 1.0
                c.barrier();
                must(run.record(c, tg, tu, td, a, uses, gx.address(), npos, out.address(), add), "expert");
            });
            std::vector<float> got(uint64_t{npos} * n);
            must(e.t.download(got.data(), out, 0, got.size() * 4), "download");
            double worst = 0, err2 = 0, ref2 = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double want = ref[i] + (add ? 1.0 : 0.0), dd = got[i] - want;
                if (!std::isfinite(got[i])) worst = 1e9;
                worst = std::max(worst, std::fabs(dd) / (mag[i] + 1e-3));
                err2 += dd * dd; ref2 += ref[i] * ref[i];
            }
            // The hidden vector is quantized after a float computation: an element next to a
            // rounding tie may move by one step, which bounds what can be expected of I8 and F16.
            const double limit = limit_scale * (a == Act::F32 ? 1e-5 : a == Act::I8 ? 3e-4 : 2e-3);
            const bool ok = worst <= limit;
            std::printf("%s expert %s/%s/%s %s add %d: worst %.2g of sum|wx|, rms %.2g of the result%s\n", what, wtype_name(tg), wtype_name(tu),
                        wtype_name(td), act_name(a), add, worst, std::sqrt(err2 / (ref2 + 1e-30)), ok ? "" : "  FAIL");
            if (!ok) ++g_failures;
        }
    }
}

void test_expert(Env& e, WType tg, WType tu, WType td, uint64_t seed) {
    constexpr uint32_t n = 5120, f = 2304, npos = 3;
    Rng r(seed);
    std::vector<std::vector<uint8_t>> store;
    auto mat = [&](WType t, uint32_t rows, uint32_t cols) {
        store.emplace_back(wtype_row_bytes(t, cols) * rows);
        random_weights(t, store.back().data(), store.back().size(), r);
        return store.back().data();
    };
    std::vector<HostExpert> host;
    const uint32_t sets[4][4] = {{1, 0, 0, 0}, {3, 0, 1, 2}, {2, 2, 0, 0}, {1, 1, 0, 0}};   // count, positions
    for (const auto& s : sets) {
        HostExpert h{mat(tg, f, n), mat(tu, f, n), mat(td, n, f), {}};
        h.use.count = s[0];
        for (uint32_t v = 0; v < s[0]; ++v) { h.use.pos[v] = static_cast<uint8_t>(s[1 + v]); h.use.weight[v] = r.uniform(0.05f, 1.0f); }
        host.push_back(h);
    }
    // Large enough for both clamps to act on part of the rows.
    std::vector<float> x = random_x(n, npos, r);
    for (auto& v : x) v *= 4;
    auto run = must(ExpertRunner::create(e.k, {n, f, 8, 16}), "ExpertRunner");
    run_experts(e, *run, "random", tg, tu, td, host, x, npos, n, f);
    ExpertUse wrong;
    wrong.count = 1;
    wrong.pos[0] = 5;
    Cmd c = must(e.d.cmd(0), "cmd");
    CHECK(run->record(c, tg, tu, td, Act::I8, {&wrong, 1}, 0, 3, 0, false).err == Err::InvalidArgument);
}

void test_real(Env& e, const Args& a) {
    size_t at = 0;
    while (at < a.rest.size() && a.rest[at] != "--gguf") ++at;
    if (at + 4 >= a.rest.size()) return;
    constexpr uint32_t n = 5120, f = 2304;
    std::ifstream in(a.rest[at + 1], std::ios::binary);
    std::vector<uint8_t> m[3];
    for (int i = 0; i < 3; ++i) {
        m[i].resize(i < 2 ? wtype_row_bytes(WType::Q1_0, n) * f : wtype_row_bytes(WType::Q1_0, f) * n);
        in.seekg(std::stoll(a.rest[at + 2 + i]));
        in.read(reinterpret_cast<char*>(m[i].data()), static_cast<std::streamsize>(m[i].size()));
    }
    CHECK(in.good());
    if (!in.good()) return;
    Rng r(77);
    HostExpert h{m[0].data(), m[1].data(), m[2].data(), {}};
    h.use.count = 2;
    h.use.pos[1] = 1;
    h.use.weight[0] = 0.4f; h.use.weight[1] = 0.7f;
    auto run = must(ExpertRunner::create(e.k, {n, f, 8, 16}), "ExpertRunner");
    run_experts(e, *run, "real weights,", WType::Q1_0, WType::Q1_0, WType::Q1_0, {h}, random_x(n, 2, r), 2, n, f);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a(argc, argv);
    auto d = must(Device::create(device_options(a)), "Device::create");
    {
        auto k = must(Kernels::create(*d), "Kernels::create");
        Transfers t = must(Transfers::create(*d), "Transfers");
        Env e{*d, *k, t};
        uint64_t seed = 100;
        for (WType w : {WType::Q1_0, WType::IQ1_S, WType::Q5_K, WType::Q8_0, WType::IQ1_M, WType::IQ2_XXS, WType::IQ2_XS, WType::BF16, WType::MXFP4, WType::F32}) {
            test_matvec(e, w, 2304, 5120, ++seed);
            test_matvec(e, w, 5120, 2304, ++seed);
            test_matvec(e, w, 100, 256, ++seed);   // rows not a multiple of the workgroup
        }
        std::printf("worst matvec error / sum|wx|: i8 %.2g, f32 %.2g, f16 %.2g, i8planar %.2g\n", g_worst[0], g_worst[1], g_worst[2], g_worst[3]);
        std::printf("int8 activations: %llu checked, %llu rounding ties taken the other way than the CPU\n", static_cast<unsigned long long>(g_act_values), static_cast<unsigned long long>(g_act_ties));
        test_expert(e, WType::Q1_0, WType::Q1_0, WType::Q1_0, 1);
        test_expert(e, WType::IQ1_S, WType::IQ1_S, WType::IQ1_S, 2);
        test_expert(e, WType::Q1_0, WType::Q1_0, WType::IQ1_S, 3);   // layer 4 of the model
        test_expert(e, WType::IQ1_M, WType::IQ2_XXS, WType::IQ2_XS, 4);
        test_real(e, a);
    }
    CHECK(d->budget().ours == 0);
    return finish(*d, a);
}
