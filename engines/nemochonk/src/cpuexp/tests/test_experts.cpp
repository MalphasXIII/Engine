#include "eng/cpuexp/prepared.h"
#include <cstring>
#include <thread>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <thread>

#include "weights.h"

using cpuexp::CpuExperts;
using cpuexp::Job;

struct Expert {
    std::unique_ptr<Guarded> m[3];
    Type t[3];
};
static Expert expert(Type g, Type u, Type d, int dim, int ffn, std::mt19937& r) {
    Expert e{{}, {g, u, d}};
    for (int k = 0; k < 3; ++k) {
        const auto bytes = quant::row_bytes(e.t[k], k < 2 ? dim : ffn) * (k < 2 ? ffn : dim);
        e.m[k] = std::make_unique<Guarded>(bytes);           // the end is aligned, not the start
        randomize(e.t[k], e.m[k]->data, bytes, r);
    }
    return e;
}
static Job job(const Expert& e, std::uint8_t mask, std::mt19937& r) {
    Job j{{e.t[0], e.m[0]->data}, {e.t[1], e.m[1]->data}, {e.t[2], e.m[2]->data}, mask, {}};
    for (float& w : j.weight) w = static_cast<float>(r() % 1000) / 1000.0f;
    return j;
}

// The same computation position by position, with the scalar int8 kernels or with exact F32 products.
static void simple(const Job& j, const float* x, int npos, int dim, int ffn, double* out, bool exact) {
    const auto mul = [&](const model::WeightSlice& s, const float* v, int rows, int cols, std::vector<float>& y) {
        y.resize(rows);
        if (exact) { quant::matvec_ref(s.type, s.data, rows, cols, v, y.data()); return; }
        quant::Activation a;
        a.quantize(v, cols);
        float* p = y.data();
        cpuexp::kernel(s.type, Isa::Scalar)(s.data, rows, &a.view(), 1, &p);
    };
    std::vector<float> g, u, y;
    for (int p = 0; p < npos; ++p) {
        if (!(j.mask >> p & 1)) continue;
        mul(j.gate, x + p * dim, ffn, dim, g), mul(j.up, x + p * dim, ffn, dim, u);
        for (int i = 0; i < ffn; ++i) {
            const double a = std::min(g[i], 10.0f);
            g[i] = static_cast<float>(a / (1 + std::exp(-a)) * std::clamp(u[i], -10.0f, 10.0f));
        }
        mul(j.down, g.data(), dim, ffn, y);
        for (int i = 0; i < dim; ++i) out[p * dim + i] += double(j.weight[p]) * y[i];
    }
}
static double gap(const std::vector<double>& ref, const std::vector<float>& got) {
    double d = 0, n = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) d += (ref[i] - got[i]) * (ref[i] - got[i]), n += ref[i] * ref[i];
    return std::sqrt(d / std::max(n, 1e-30));
}

// The prepared copies must give the same bits as IQ1_S.
static void prepared_copies(std::mt19937& r) {
    if (!cpuexp::Prepared::supported()) return;
    constexpr int dim = 512, ffn = 768, count = 5;
    std::vector<Expert> e;
    for (int i = 0; i < count; ++i) e.push_back(expert(Type::IQ1_S, Type::IQ1_S, Type::IQ1_S, dim, ffn, r));
    cpuexp::Prepared ready({dim, ffn, 2, 8, 3 * cpuexp::Prepared::expert_bytes(dim, ffn), 100});
    for (int turn = 0; turn < 3; ++turn)
        for (int i = 0; i < count; ++i) {
            ready.pass();
            for (int k = 0; k <= 4 * turn; ++k) ready.needed(1, i);
            if (!ready.wants(1, i)) continue;
            ready.prepare(1, i, {e[i].m[0]->data, e[i].m[1]->data, e[i].m[2]->data, nullptr, 0});
            int layer = 0, which = 0;
            cpuexp::Prepared::Source s;
            while (!ready.finished(layer, which, s)) std::this_thread::yield();
            CHECK(layer == 1 && which == i && s.gate == e[i].m[0]->data);
            ready.accept(true);
            CHECK(ready.find(1, i) && !ready.find(0, i));
        }
    CHECK(ready.count() == 3 && ready.made() >= 3);
    par::Pool pool({4});
    cpuexp::CpuExperts cpu(pool, {dim, ffn, 8, 10.0f});
    std::vector<float> x(8 * dim);
    std::normal_distribution<float> normal;
    for (float& v : x) v = normal(r);
    int compared = 0;
    for (int npos = 1; npos <= 8; ++npos)
        for (int i = 0; i < count; ++i) {
            const std::uint8_t* at = ready.find(1, i);
            if (!at) continue;
            Job j = job(e[i], static_cast<std::uint8_t>((1 << npos) - 1), r);
            std::vector<float> plain(npos * dim), fast(npos * dim);
            cpu.set_input(x.data(), npos);
            cpu.start({&j, 1}), cpu.finish(plain.data());
            for (int k = 0; k < 3; ++k) j.ready[k] = at + ready.plane(k);
            cpu.start({&j, 1}), cpu.finish(fast.data());
            CHECK(!std::memcmp(plain.data(), fast.data(), plain.size() * 4));
            ++compared;
        }
    std::printf("prepared copies: %d products, same bits\n", compared);
}

int main() {
    constexpr int dim = 512, ffn = 768;
    std::mt19937 r(11);
    { std::mt19937 own(12); prepared_copies(own); }
    std::normal_distribution<float> g;
    par::Pool pool({4});
    const Type wide[] = {Type::Q1_0, Type::IQ1_S, Type::IQ2_XS};
    const Type narrow[] = {Type::Q1_0, Type::IQ1_S, Type::IQ1_M, Type::IQ2_XXS, Type::IQ2_XS};
    std::vector<Expert> bank;
    for (int i = 0; i < 40; ++i) {
        const Type t = wide[r() % 3];
        bank.push_back(i % 8 == 7 ? expert(Type::MXFP4, Type::MXFP4, Type::MXFP4, dim, ffn, r)
                                  : expert(t, i % 5 ? t : wide[r() % 3], narrow[r() % 5], dim, ffn, r));
    }
    CpuExperts cpu(pool, {dim, ffn});
    double worst = 0, rounding = 0;
    for (int round = 0; round < 60; ++round) {
        const int npos = 1 + int(r() % 8);
        std::vector<float> x(npos * dim), out(npos * dim);
        for (float& v : x) v = g(r);
        std::vector<double> ref(npos * dim), exact = ref;
        for (int i = 0; i < npos * dim; ++i) out[i] = g(r) * .01f, ref[i] = exact[i] = out[i];
        cpu.set_input(x.data(), npos);
        const std::vector<float> kept = x;
        std::fill(x.begin(), x.end(), NAN);                  // x may be reused at once
        for (int part = 0; part < 1 + round % 3; ++part) {
            std::vector<Job> jobs;
            const int n = round % 10 == 0 ? 48 : int(r() % 9);
            for (int k = 0; k < n; ++k) jobs.push_back(job(bank[r() % bank.size()], static_cast<std::uint8_t>(r() % (1u << npos)), r));
            for (const Job& j : jobs)
                for (bool e : {false, true}) simple(j, kept.data(), npos, dim, ffn, (e ? exact : ref).data(), e);
            cpu.start(jobs);
            while (round % 2 && !cpu.finished()) std::this_thread::yield();
            cpu.finish(out.data());
        }
        worst = std::max(worst, gap(ref, out)), rounding = std::max(rounding, gap(exact, out));
    }
    CHECK(worst <= 2e-6);
    std::printf("against scalar kernels: %.2e; against exact F32 products: %.2e (rounding of the activations)\n", worst, rounding);

    // Same bits whatever the threads.
    std::vector<float> x(3 * dim), first(3 * dim);
    for (float& v : x) v = g(r);
    std::vector<Job> jobs;
    for (int k = 0; k < 9; ++k) jobs.push_back(job(bank[k * 4], static_cast<std::uint8_t>(1 + r() % 7), r));
    for (int threads : {1, 2, 4, 8}) {
        par::Pool p({threads});
        CpuExperts c(p, {dim, ffn});
        for (int k = 0; k < 250; ++k) {
            std::vector<float> out(3 * dim);
            c.set_input(x.data(), 3);
            c.start(jobs);
            c.finish(out.data());
            if (threads == 1 && !k) first = out;
            CHECK(!std::memcmp(out.data(), first.data(), out.size() * 4));
        }
    }
    {
        CpuExperts c(pool, {dim, ffn});
        c.set_input(x.data(), 3);
        CHECK(c.finished());
        std::vector<float> out(3 * dim, 1.0f);
        c.start({});
        CHECK(c.finished());
        c.finish(out.data());
        CHECK(out == std::vector<float>(3 * dim, 1.0f));
        const auto refuses = [&](const Job& j) {
            try { c.start({&j, 1}); return false; } catch (const std::invalid_argument&) { return true; }
        };
        Job j = jobs[0];
        j.mask = 8;
        CHECK(refuses(j));
        j = jobs[0], j.up.data = nullptr;
        CHECK(refuses(j));
        j = jobs[0], j.gate.type = Type::Q8_0;
        CHECK(refuses(j));
        c.start(jobs);                                       // destroyed while running
    }
    pool.for_each(8, [](std::int64_t, int) {});              // the pool still works
    std::printf(failures ? "%d failures\n" : "all passed\n", failures);
    return failures != 0;
}
