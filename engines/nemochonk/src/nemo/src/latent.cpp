#include "latent.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include "columns.h"
#include "eng/cpuexp/cpu_experts.h"

namespace eng::nemo {
namespace {
constexpr std::int64_t kUpRow = Latent::kIn / 32 * 17, kDownRow = Latent::kHidden / 32 * 17;

// Squared ReLU with a soft ceiling: (16 tanh(x / 16))^2 for x > 0. The quotient of polynomials is tanh within
// 2e-6 up to 3; beyond, where weights almost never go, within 1e-3.
void activate(float* x, std::int64_t n) {
    const __m256 k = _mm256_set1_ps(1.0f / 16), top = _mm256_set1_ps(4.97f);
    for (std::int64_t i = 0; i < n; i += 8) {
        const __m256 t = _mm256_min_ps(_mm256_mul_ps(_mm256_max_ps(_mm256_loadu_ps(x + i), _mm256_setzero_ps()), k), top), s = _mm256_mul_ps(t, t);
        __m256 a = _mm256_add_ps(s, _mm256_set1_ps(378)), b = _mm256_fmadd_ps(s, _mm256_set1_ps(28), _mm256_set1_ps(3150));
        a = _mm256_fmadd_ps(a, s, _mm256_set1_ps(17325)), b = _mm256_fmadd_ps(b, s, _mm256_set1_ps(62370));
        a = _mm256_fmadd_ps(a, s, _mm256_set1_ps(135135)), b = _mm256_fmadd_ps(b, s, _mm256_set1_ps(135135));
        const __m256 y = _mm256_mul_ps(_mm256_set1_ps(16), _mm256_div_ps(_mm256_mul_ps(t, a), b));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(y, y));
    }
}
}  // namespace

Latent::Latent(par::Pool& pool)
    : pool_(pool), fn_(cpuexp::kernel(quant::Type::MXFP4, quant::best_isa())), xq_(kMaxPos), hq_(std::size_t{kMaxJobs} * kMaxPos),
      h_(std::size_t{kMaxJobs} * kMaxPos * kHidden), y_(std::size_t{kMaxJobs} * kMaxPos * kIn), work_(kMaxJobs) {}

void Latent::start(const float* x, std::uint32_t npos, std::span<const Job> jobs) {
    if (npos < 1 || npos > kMaxPos || jobs.size() > static_cast<std::size_t>(kMaxJobs)) throw std::invalid_argument("Latent: too much work");
    n_ = static_cast<std::int64_t>(jobs.size()), npos_ = npos;
    if (!n_) return;
    for (std::uint32_t v = 0; v < npos; ++v) xq_[v].quantize(x + v * kIn, kIn);
    for (std::int64_t j = 0; j < n_; ++j) {
        Work& w = work_[j];
        w.job = jobs[j], w.count = 0;
        for (std::uint32_t v = 0; v < npos; ++v)
            if (w.job.mask >> v & 1) w.x[w.count] = xq_[v].view(), w.pos[w.count++] = static_cast<int>(v);
        w.left.store(up_bands_), w.ready.store(false);
    }
    next_.store(0);
    pool_.start(n_ * (up_bands_ + kDownBands), [](void* s, std::int64_t, int worker) { static_cast<Latent*>(s)->step(worker); }, this);
}

void Latent::split(int pieces) {
    if (pieces < 4 || pieces > 64 || pieces & (pieces - 1)) throw std::invalid_argument("Latent: 4 to 64 pieces");
    up_bands_ = pieces;
}

void Latent::finish(float* out) {
    std::fill_n(out, npos_ * kIn, 0.0f);
    if (!n_) return;
    pool_.finish();
    for (std::int64_t j = 0; j < n_; ++j)
        for (int v = 0; v < work_[j].count; ++v) {
            const float *y = &y_[(j * kMaxPos + v) * kIn], w = work_[j].job.weight[work_[j].pos[v]];
            float* o = out + static_cast<std::size_t>(work_[j].pos[v]) * kIn;
            for (std::uint32_t i = 0; i < kIn; ++i) o[i] += w * y[i];
        }
}

void Latent::trace(bool on) { tracing_ = on, spans_.assign(static_cast<std::size_t>(pool_.size()), {}); }
std::vector<Latent::Span> Latent::spans() {
    std::vector<Span> all;
    for (auto& s : spans_) all.insert(all.end(), s.begin(), s.end()), s.clear();
    return all;
}
void Latent::step(int worker) {
    if (!tracing_) { work(); return; }
    const auto now = [] { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = now();
    const std::uint64_t bytes = work();
    spans_[static_cast<std::size_t>(worker)].push_back({worker, bytes >> 63 ? 1 : 0, t0, now(), bytes & ~(1ull << 63)});
}

// Tasks are claimed in one order, all the up bands first: a down band only waits for tasks already running.
std::uint64_t Latent::work() {
    const std::int64_t t = next_.fetch_add(1);
    const bool up = t < n_ * up_bands_;
    const std::int64_t d = up ? t : t - n_ * up_bands_, per = up ? up_bands_ : kDownBands, j = d / per, band = d % per;
    Work& w = work_[j];
    float* y[kMaxPos];
    if (up) {
        const std::int64_t rows = kHidden / up_bands_;
        for (int v = 0; v < w.count; ++v) y[v] = &h_[(j * kMaxPos + v) * kHidden + band * rows];
        fn_(w.job.up + band * rows * kUpRow, rows, w.x, w.count, y);
        if (w.left.fetch_sub(1) != 1) return rows * kUpRow;
        for (int v = 0; v < w.count; ++v) {
            float* h = &h_[(j * kMaxPos + v) * kHidden];
            activate(h, kHidden);
            quant::Activation& a = hq_[j * kMaxPos + v];
            a.quantize(h, kHidden);
            w.h[v] = a.view();
        }
        w.ready.store(true, std::memory_order_release);
        return rows * kUpRow;
    }
    while (!w.ready.load(std::memory_order_acquire)) _mm_pause();
    if (w.job.columns) {                                   // little work: by whole positions
        for (std::int64_t v = band; v < w.count; v += kDownBands) columns::multiply(w.job.columns, w.h[v], &y_[(j * kMaxPos + v) * kIn]);
        std::uint64_t bytes = 0;
        if (tracing_ && !band)                             // what the positions read together
            for (std::int64_t b = 0; b < kHidden; b += 32) {
                int used = 0;
                for (std::int64_t i = b; i < b + 32; ++i) { bool any = false; for (int v = 0; v < w.count; ++v) any |= w.h[v].a[i] != 0; used += any; }
                if (used) bytes += static_cast<std::uint64_t>(columns::kRows + used * columns::kRows / 2);
            }
        return bytes | 1ull << 63;
    }
    constexpr std::int64_t rows = kIn / kDownBands;
    for (int v = 0; v < w.count; ++v) y[v] = &y_[(j * kMaxPos + v) * kIn + band * rows];
    fn_(w.job.down + band * rows * kDownRow, rows, w.h, w.count, y);
    return rows * kDownRow | 1ull << 63;
}

}  // namespace eng::nemo
