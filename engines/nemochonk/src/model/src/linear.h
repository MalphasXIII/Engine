// Dot product, thread pool and matrix product. Internal to eng_model.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "quant/quant.h"

namespace eng::model {

// Exact products of floats summed in double over 16 interleaved lanes. The AVX2 and the plain version
// give identical bits, so results do not depend on the CPU.
double dot(const float* a, const float* b, std::int64_t n);
double dot_plain(const float* a, const float* b, std::int64_t n);
double dot_avx2(const float* a, const float* b, std::int64_t n);

class ThreadPool {
public:
    explicit ThreadPool(int threads);  // the calling thread counts as one
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Calls fn(begin, end) on ranges of at most `grain` indices covering [0, n), and waits. One caller
    // at a time, not reentrant. The first exception thrown by fn is rethrown here.
    void run(std::int64_t n, std::int64_t grain, const std::function<void(std::int64_t, std::int64_t)>& fn);

private:
    void work();
    void drain();

    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::uint64_t round_ = 0;
    int busy_ = 0;
    bool stop_ = false;
    const std::function<void(std::int64_t, std::int64_t)>* fn_ = nullptr;
    std::atomic<std::int64_t> next_{0};
    std::int64_t n_ = 0, grain_ = 1;
    std::exception_ptr error_;
};

// `rows` consecutive rows of `cols` elements, not owned.
struct MatrixView {
    quant::Type type = quant::Type::F32;
    const std::uint8_t* data = nullptr;
    std::int64_t rows = 0, cols = 0;
};

// y[v * w.rows + r] = W[r] . x[v * w.cols ..] for n vectors. Each row is decoded once.
void multiply(ThreadPool& pool, const MatrixView& w, const float* x, std::int64_t n, float* y);

}  // namespace eng::model
