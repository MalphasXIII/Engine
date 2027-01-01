#include "linear.h"

#include <algorithm>
#include <stdexcept>

namespace eng::model {

double dot(const float* a, const float* b, std::int64_t n) {
    static const auto fn = quant::cpu_features().avx2 ? dot_avx2 : dot_plain;
    return fn(a, b, n);
}

double dot_plain(const float* a, const float* b, std::int64_t n) {
    double lane[16] = {};
    std::int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int l = 0; l < 16; ++l) lane[l] += static_cast<double>(a[i + l]) * b[i + l];
    for (; i < n; ++i) lane[i % 16] += static_cast<double>(a[i]) * b[i];
    for (int step = 8; step > 0; step /= 2)
        for (int l = 0; l < step; ++l) lane[l] += lane[l + step];
    return lane[0];
}

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < threads; ++i) threads_.emplace_back([this] { work(); });
}

ThreadPool::~ThreadPool() {
    {
        const std::lock_guard lock(mutex_);
        stop_ = true;
    }
    start_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void ThreadPool::drain() {
    for (;;) {
        const std::int64_t begin = next_.fetch_add(grain_);
        if (begin >= n_) return;
        try {
            (*fn_)(begin, std::min(begin + grain_, n_));
        } catch (...) {
            const std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }
}

void ThreadPool::work() {
    std::uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
        start_.wait(lock, [&] { return stop_ || round_ != seen; });
        if (stop_) return;
        seen = round_;
        lock.unlock();
        drain();
        lock.lock();
        if (--busy_ == 0) done_.notify_one();
    }
}

void ThreadPool::run(std::int64_t n, std::int64_t grain, const std::function<void(std::int64_t, std::int64_t)>& fn) {
    if (n <= 0) return;
    {
        const std::lock_guard lock(mutex_);
        fn_ = &fn;
        n_ = n;
        grain_ = std::max<std::int64_t>(grain, 1);
        next_ = 0;
        error_ = nullptr;
        busy_ = static_cast<int>(threads_.size());
        ++round_;
    }
    start_.notify_all();
    drain();
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return busy_ == 0; });
    if (error_) std::rethrow_exception(error_);
}

void multiply(ThreadPool& pool, const MatrixView& w, const float* x, std::int64_t n, float* y) {
    const std::int64_t row_bytes = quant::row_bytes(w.type, w.cols);
    if (row_bytes < 0) throw std::runtime_error("matrix of an unsupported type or width");
    pool.run(w.rows, 16, [&](std::int64_t begin, std::int64_t end) {
        std::vector<float> row(static_cast<std::size_t>(w.cols));
        for (std::int64_t r = begin; r < end; ++r) {
            quant::decode_row(w.type, w.data + r * row_bytes, row.data(), w.cols);
            for (std::int64_t v = 0; v < n; ++v) y[v * w.rows + r] = static_cast<float>(dot(row.data(), x + v * w.cols, w.cols));
        }
    });
}

}  // namespace eng::model
