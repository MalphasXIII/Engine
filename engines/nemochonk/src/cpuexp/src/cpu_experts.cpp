#include "eng/cpuexp/cpu_experts.h"

#include <immintrin.h>
#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

#include "kernels.h"

namespace eng::cpuexp {

namespace {

constexpr std::uint32_t kPositions = 8;
constexpr std::int64_t kBand = 128;          // rows of a task; the Q1_0 kernel works by 64
constexpr std::int64_t kSumBand = 1024;

struct Free { void operator()(void* p) const { _aligned_free(p); } };
using Floats = std::unique_ptr<float[], Free>;
Floats floats(std::size_t n) {
    auto* p = static_cast<float*>(_aligned_malloc(n * sizeof(float), 64));
    if (!p) throw std::bad_alloc();
    return Floats(p);
}

void swiglu(const float* gate, const float* up, std::int64_t n, float limit, float* h) {
    if (quant::cpu_features().avx2) return detail::swiglu_avx2(gate, up, n, limit, h);
    for (std::int64_t i = 0; i < n; ++i) {
        const double g = limit > 0 ? std::min(gate[i], limit) : gate[i];
        const double u = limit > 0 ? std::clamp(up[i], -limit, limit) : up[i];
        h[i] = static_cast<float>(g / (1.0 + std::exp(-g)) * u);
    }
}
void add_scaled(float* sum, const float* y, float w, std::int64_t n) {
    if (quant::cpu_features().avx2) return detail::add_scaled_avx2(sum, y, w, n);
    for (std::int64_t i = 0; i < n; ++i) sum[i] += w * y[i];
}

}  // namespace

// Tasks are claimed in one order: all the gate and up bands, all the down bands, then the sums.
// A claimed task may only wait for tasks claimed before it, which are running on other threads.
struct CpuExperts::Impl {
    struct Matrix {
        quant::MatVecI8Fn fn = nullptr;
        const std::uint8_t* data = nullptr;
        std::int64_t stride = 0;
    };
    struct Work {
        Matrix m[3];                              // gate, up, down
        quant::Type down_type{};
        std::uint32_t count = 0;                  // positions
        std::uint8_t at[kPositions] = {};
        float weight[kPositions] = {};
        quant::ActivationView x[kPositions], h[kPositions];
        std::atomic<std::uint32_t> left{0};       // gate and up bands not finished
        std::atomic<bool> ready{false};           // h is there
    };

    par::Pool& pool;
    const Shape shape;
    std::uint32_t npos = 0;
    std::unique_ptr<Work[]> work;
    std::uint32_t jobs = 0;
    std::vector<quant::Activation> xq, hq;        // [8], [max_jobs][8]
    bool tables = false;                          // xq holds the Q1_0 tables
    Floats x, up, gate, down, sum;                // up, gate: [max_jobs][8][ffn]; down: [max_jobs][8][dim]
    std::int64_t up_bands, down_bands, sum_bands;
    std::atomic<std::int64_t> next{0}, down_left{0};
    bool running = false;

    Impl(par::Pool& p, const Shape& s) : pool(p), shape(s) {
        if (!s.dim || !s.ffn || s.dim % 128 || s.ffn % 128 || !s.max_jobs || s.max_jobs > 4096 || !(s.limit >= 0))
            throw std::invalid_argument("CpuExperts: bad shape");
        const std::size_t cells = std::size_t{s.max_jobs} * kPositions;
        work = std::make_unique<Work[]>(s.max_jobs);
        x = floats(std::size_t{kPositions} * s.dim), sum = floats(std::size_t{kPositions} * s.dim);
        gate = floats(cells * s.ffn), up = floats(cells * s.ffn), down = floats(cells * s.dim);
        xq.resize(kPositions), hq.resize(cells);
        // Every buffer gets its final size now: workers never allocate.
        std::fill_n(x.get(), s.dim, 0.0f);
        for (auto& a : xq) if (!a.quantize(x.get(), s.dim, quant::Type::Q1_0)) throw std::bad_alloc();
        std::fill_n(gate.get(), s.ffn, 0.0f);
        for (auto& a : hq) if (!a.quantize(gate.get(), s.ffn, quant::Type::Q1_0)) throw std::bad_alloc();
        up_bands = (s.ffn + kBand - 1) / kBand, down_bands = (s.dim + kBand - 1) / kBand;
        sum_bands = (s.dim + kSumBand - 1) / kSumBand;
    }

    static float* cell(const Floats& f, std::size_t job, std::uint32_t p, std::uint32_t n) {
        return f.get() + (job * kPositions + p) * n;
    }
    static void band(const Matrix& m, const quant::ActivationView* v, std::uint32_t count, float* const* y, std::int64_t row, std::int64_t rows) {
        float* at[kPositions];
        for (std::uint32_t p = 0; p < count; ++p) at[p] = y[p] + row;
        m.fn(m.data + row * m.stride, rows, v, static_cast<int>(count), at);
    }

    void expand(std::size_t j, std::int64_t task) {
        Work& w = work[j];
        const bool is_up = task >= up_bands;
        const std::int64_t row = (is_up ? task - up_bands : task) * kBand, rows = std::min<std::int64_t>(kBand, shape.ffn - row);
        float* y[kPositions];
        for (std::uint32_t p = 0; p < w.count; ++p) y[p] = cell(is_up ? up : gate, j, p, shape.ffn);
        band(w.m[is_up], w.x, w.count, y, row, rows);
        if (w.left.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
        for (std::uint32_t p = 0; p < w.count; ++p) {
            float* g = cell(gate, j, p, shape.ffn);
            swiglu(g, cell(up, j, p, shape.ffn), shape.ffn, shape.limit, g);
            quant::Activation& a = hq[j * kPositions + p];
            a.quantize(g, shape.ffn, w.down_type);
            w.h[p] = a.view();
        }
        w.ready.store(true, std::memory_order_release);
    }
    void contract(std::size_t j, std::int64_t task) {
        Work& w = work[j];
        while (!w.ready.load(std::memory_order_acquire)) _mm_pause();
        const std::int64_t row = task * kBand, rows = std::min<std::int64_t>(kBand, shape.dim - row);
        float* y[kPositions];
        for (std::uint32_t p = 0; p < w.count; ++p) y[p] = cell(down, j, p, shape.dim);
        band(w.m[2], w.h, w.count, y, row, rows);
        down_left.fetch_sub(1, std::memory_order_acq_rel);
    }
    void add(std::int64_t task) {
        while (down_left.load(std::memory_order_acquire) > 0) _mm_pause();
        const std::int64_t row = task * kSumBand, rows = std::min<std::int64_t>(kSumBand, shape.dim - row);
        for (std::uint32_t p = 0; p < npos; ++p) std::fill_n(sum.get() + std::size_t{p} * shape.dim + row, rows, 0.0f);
        for (std::uint32_t j = 0; j < jobs; ++j)
            for (std::uint32_t p = 0; p < work[j].count; ++p)
                add_scaled(sum.get() + std::size_t{work[j].at[p]} * shape.dim + row, cell(down, j, p, shape.dim) + row, work[j].weight[p], rows);
    }
    std::int64_t tasks() const { return jobs * (2 * up_bands + down_bands) + sum_bands; }

    static void run(void* self, std::int64_t, int) {
        Impl& d = *static_cast<Impl*>(self);
        std::int64_t t = d.next.fetch_add(1, std::memory_order_relaxed);
        const std::int64_t first = d.jobs * 2 * d.up_bands, second = d.jobs * d.down_bands;
        if (t < first) return d.expand(static_cast<std::size_t>(t / (2 * d.up_bands)), t % (2 * d.up_bands));
        t -= first;
        if (t < second) return d.contract(static_cast<std::size_t>(t / d.down_bands), t % d.down_bands);
        d.add(t - second);
    }
};

CpuExperts::CpuExperts(par::Pool& pool, const Shape& shape) : impl_(std::make_unique<Impl>(pool, shape)) {}
CpuExperts::~CpuExperts() {
    if (impl_->running) impl_->pool.finish();
}

void CpuExperts::set_input(const float* x, std::uint32_t npos) {
    Impl& d = *impl_;
    if (d.running) throw std::logic_error("CpuExperts: set_input before finish");
    if (npos < 1 || npos > kPositions) throw std::invalid_argument("CpuExperts: 1 to 8 positions");
    d.npos = npos;
    d.tables = false;
    // Kept so that the Q1_0 tables are built only if a job needs them.
    std::copy_n(x, std::size_t{npos} * d.shape.dim, d.x.get());
    for (std::uint32_t p = 0; p < npos; ++p) d.xq[p].quantize(d.x.get() + std::size_t{p} * d.shape.dim, d.shape.dim);
}

void CpuExperts::start(std::span<const Job> jobs) {
    Impl& d = *impl_;
    if (d.running) throw std::logic_error("CpuExperts: start before finish");
    if (jobs.size() > d.shape.max_jobs) throw std::invalid_argument("CpuExperts: too many experts");
    d.jobs = 0;
    std::uint32_t n = 0;
    bool tables = false;
    for (const Job& j : jobs) {
        if (!j.mask) continue;
        if (j.mask >> d.npos) throw std::invalid_argument("CpuExperts: position outside the input");
        Impl::Work& w = d.work[n];
        const model::WeightSlice* s[3] = {&j.gate, &j.up, &j.down};
        for (int k = 0; k < 3; ++k) {
            w.m[k] = {kernel(s[k]->type, quant::best_isa()), s[k]->data, quant::row_bytes(s[k]->type, k < 2 ? d.shape.dim : d.shape.ffn)};
            if (j.ready[k]) w.m[k] = {detail::iq1_s_ready_avx512, j.ready[k], detail::iq1_s_ready_stride((k < 2 ? d.shape.dim : d.shape.ffn) / 256)};
            if (!w.m[k].fn || !s[k]->data || w.m[k].stride <= 0) throw std::invalid_argument("CpuExperts: no kernel for these weights");
        }
        tables = tables || j.gate.type == quant::Type::Q1_0 || j.up.type == quant::Type::Q1_0;
        w.down_type = j.down.type;
        w.count = 0;
        for (std::uint32_t p = 0; p < d.npos; ++p)
            if (j.mask >> p & 1) w.at[w.count] = static_cast<std::uint8_t>(p), w.weight[w.count++] = j.weight[p];
        w.left.store(static_cast<std::uint32_t>(2 * d.up_bands), std::memory_order_relaxed);
        w.ready.store(false, std::memory_order_relaxed);
        ++n;
    }
    if (!n) return;
    if (tables && !d.tables) {
        for (std::uint32_t p = 0; p < d.npos; ++p) d.xq[p].quantize(d.x.get() + std::size_t{p} * d.shape.dim, d.shape.dim, quant::Type::Q1_0);
        d.tables = true;
    }
    for (std::uint32_t j = 0; j < n; ++j)
        for (std::uint32_t p = 0; p < d.work[j].count; ++p) d.work[j].x[p] = d.xq[d.work[j].at[p]].view();
    d.jobs = n;
    d.next.store(0, std::memory_order_relaxed);
    d.down_left.store(n * d.down_bands, std::memory_order_relaxed);
    d.pool.start(d.tasks(), Impl::run, &d);
    d.running = true;
}

bool CpuExperts::finished() const { return !impl_->running || impl_->pool.finished(); }

void CpuExperts::finish(float* out) {
    Impl& d = *impl_;
    if (!d.running) return;
    d.pool.finish();
    d.running = false;
    add_scaled(out, d.sum.get(), 1.0f, std::int64_t{d.npos} * d.shape.dim);
}

}  // namespace eng::cpuexp
