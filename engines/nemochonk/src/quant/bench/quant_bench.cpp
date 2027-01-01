// Throughput of the CPU kernels on synthetic weights.
//
// One "expert" is two 5120 -> 2304 matrices and one 2304 -> 5120 matrix. A pass applies the
// expert to a batch of vectors, activation quantization included (done by one thread; the
// third matrix gets an independent random vector, the nonlinearity between them is not part
// of the benchmark). GB/s = bytes of weights read per second, 1 GB = 1e9 bytes: with a batch
// the weights are counted once.
//
// Working sets: "L2" = the first 512 rows of each matrix of one expert, reused;
//               "L3" = one expert reused; "RAM" = as many experts as fill --mib, in turn.
//
// Usage: quant_bench [--type Q1_0|IQ1_S|IQ1_M] [--isa scalar|avx2|avx512] [--threads N]
//                    [--batch N] [--set L2|L3|RAM] [--mib 512] [--reps 9] [--ms 150]
//                    [--quiet 0.03] [--wait 30] [--chunk 256] [--read]
#include <windows.h>

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "quant/quant.h"

using namespace eng::quant;
using Clock = std::chrono::steady_clock;

// Threads spin between jobs. Thread i is pinned: one per core first, then the siblings
// (assumes logical CPUs 2c and 2c+1 share core c, as Windows numbers them on this machine).
class Pool {
public:
    explicit Pool(int n) : n_(n) {
        pin(0);
        for (int i = 1; i < n; ++i) threads_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_ = true;
        epoch_.fetch_add(1, std::memory_order_release);
        for (auto& t : threads_) t.join();
    }
    int size() const { return n_; }
    void run(const std::function<void(int)>& job) {
        job_ = &job;
        left_.store(n_ - 1, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        job(0);
        while (left_.load(std::memory_order_acquire) != 0) _mm_pause();
    }

private:
    static void pin(int i) {
        const int cores = std::max(1u, std::thread::hardware_concurrency()) / 2;
        const int cpu = i < cores ? 2 * i : 2 * (i - cores) + 1;
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
    }
    void loop(int i) {
        pin(i);
        for (unsigned seen = 0;;) {
            unsigned now;
            while ((now = epoch_.load(std::memory_order_acquire)) == seen) _mm_pause();
            seen = now;
            if (stop_) return;
            (*job_)(i);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    std::vector<std::thread> threads_;
    const std::function<void(int)>* job_ = nullptr;
    std::atomic<unsigned> epoch_{0};
    std::atomic<int> left_{0};
    std::atomic<bool> stop_{false};
};

struct Matrix { int64_t rows, cols; };
constexpr Matrix kExpert[3] = {{2304, 5120}, {2304, 5120}, {5120, 2304}};

struct Options {
    std::string type, isa, set;
    int threads = 0, batch = 0, reps = 9;
    double ms = 150;
    double quiet = 0.03;
    double wait = 30;
    int64_t mib = 512, chunk = 256;
    bool read = false;
};

static uint8_t* allocate(int64_t bytes) {
    void* p = VirtualAlloc(nullptr, static_cast<size_t>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) { std::printf("allocation of %lld bytes failed\n", bytes); std::exit(1); }
    return static_cast<uint8_t*>(p);
}

static int64_t expert_bytes(Type t) {
    int64_t b = 0;
    for (const Matrix& m : kExpert) b += row_bytes(t, m.cols) * m.rows;
    return b;
}

// Random codes, block scales in a sane range (no subnormals or infinities).
static void fill(Type t, uint8_t* w, int64_t bytes) {
    std::mt19937_64 rng(1);
    for (int64_t i = 0; i + 8 <= bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(w + i, &v, 8);
    }
    const int64_t bb = type_traits(t)->block_bytes;
    for (int64_t i = 0; i + bb <= bytes; i += bb) {
        const int hi = t == Type::IQ1_M ? 55 : 1;  // byte holding the f16 exponent
        w[i + hi] = static_cast<uint8_t>((w[i + hi] & 0x8f) | 0x10);
        if (t == Type::IQ1_M) w[i + 53] = static_cast<uint8_t>((w[i + 53] & 0x3f) | 0x40);
    }
}

struct Spread {
    double min, med, max;  // seconds per pass
    double load;           // highest CPU load of other processes among the samples kept, 0..1
    int rejected;          // samples discarded because of that load
};

// Busy CPU seconds, summed over logical CPUs: whole system, and this process.
struct CpuTime {
    double system, self;
    static CpuTime now() {
        const auto sec = [](const FILETIME& f) {
            return static_cast<double>((uint64_t{f.dwHighDateTime} << 32) | f.dwLowDateTime) * 1e-7;
        };
        FILETIME idle, kernel, user, created, exited, pk, pu;
        GetSystemTimes(&idle, &kernel, &user);  // kernel includes idle
        GetProcessTimes(GetCurrentProcess(), &created, &exited, &pk, &pu);
        return {sec(kernel) - sec(idle) + sec(user), sec(pk) + sec(pu)};
    }
};

// Repeats `pass` for at least `ms` per sample, after one warm-up sample. A sample during which
// other processes used more than --quiet of the CPU is dropped, and repeated after a pause. After
// --wait seconds noisy samples are kept, and `load` shows it.
static Spread sample(const Options& o, const std::function<void()>& pass) {
    std::vector<double> t;
    double load = 0;
    int rejected = 0;
    const int cpus = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const auto start = Clock::now();
    for (bool warm = false; t.size() < static_cast<size_t>(o.reps); warm = true) {
        const CpuTime c0 = CpuTime::now();
        const auto t0 = Clock::now();
        int n = 0;
        double s;
        do {
            pass();
            ++n;
            s = std::chrono::duration<double>(Clock::now() - t0).count();
        } while (s * 1000 < o.ms);
        const CpuTime c1 = CpuTime::now();
        const double other = ((c1.system - c0.system) - (c1.self - c0.self)) / (s * cpus);
        if (!warm) continue;
        if (other > o.quiet && std::chrono::duration<double>(Clock::now() - start).count() < o.wait) {
            ++rejected;
            Sleep(200);
            continue;
        }
        load = std::max(load, other);
        t.push_back(s / n);
    }
    std::sort(t.begin(), t.end());
    return {t.front(), t[t.size() / 2], t.back(), load, rejected};
}

static void bench(const Options& o, Type t, Isa isa, const char* set, int threads, int batch, const uint8_t* w,
                  int64_t experts) {
    const MatVecI8Fn fn = matvec_i8_kernel(t, isa);
    if (!fn) return;
    const bool small = set[0] == 'L' && set[1] == '2';
    Pool pool(threads);

    std::mt19937 rng(2);
    std::normal_distribution<float> gauss;
    std::vector<std::vector<float>> xs[3], ys[3];
    std::vector<Activation> act[3];
    std::vector<ActivationView> views[3];
    for (int m = 0; m < 3; ++m) {
        act[m].resize(batch);
        views[m].resize(batch);
        for (int v = 0; v < batch; ++v) {
            std::vector<float> x(static_cast<size_t>(kExpert[m].cols));
            for (float& e : x) e = gauss(rng);
            xs[m].push_back(std::move(x));
            ys[m].emplace_back(static_cast<size_t>(kExpert[m].rows));
        }
    }

    int64_t bytes = 0, next = 0;
    for (const Matrix& m : kExpert) bytes += row_bytes(t, m.cols) * (small ? 512 : m.rows);
    const Spread s = sample(o, [&] {
        const uint8_t* p = w + next * expert_bytes(t);
        next = (next + 1) % experts;
        for (int m = 0; m < 3; ++m) {
            const int64_t stride = row_bytes(t, kExpert[m].cols);
            const int64_t rows = small ? 512 : kExpert[m].rows;
            // Matrices 0 and 1 share their input.
            const int in = m == 1 ? 0 : m;
            if (m != 1)
                for (int v = 0; v < batch; ++v) {
                    act[m][v].quantize(xs[m][v].data(), kExpert[m].cols, t);
                    views[m][v] = act[m][v].view();
                }
            // Threads take --chunk rows at a time (the Q1_0 kernel works on tiles of 64).
            std::atomic<int64_t> cursor{0};
            pool.run([&](int) {
                for (;;) {
                    const int64_t a = cursor.fetch_add(o.chunk, std::memory_order_relaxed);
                    if (a >= rows) return;
                    float* y[kMaxBatch];
                    for (int v = 0; v < batch; ++v) y[v] = ys[m][v].data() + a;
                    fn(p + a * stride, std::min<int64_t>(o.chunk, rows - a), views[in].data(), batch, y);
                }
            });
            p += row_bytes(t, kExpert[m].cols) * kExpert[m].rows;
        }
    });
    const double gb = static_cast<double>(bytes) / 1e9;
    std::printf("%-6s %-7s %-4s thr %d batch %d | GB/s med %7.2f  min %7.2f  max %7.2f", type_traits(t)->name,
                isa_name(isa), set, threads, batch, gb / s.med, gb / s.max, gb / s.min);
    if (!small)
        std::printf(" | ms/expert med %8.3f  min %8.3f  max %8.3f | per vector %8.3f", s.med * 1e3, s.min * 1e3,
                    s.max * 1e3, s.med * 1e3 / batch);
    std::printf(" | other load %2.0f%% rejected %d\n", s.load * 100, s.rejected);
    std::fflush(stdout);
}

// Upper bound for comparison: the same buffer only read (OR of 32-byte loads).
static void bench_read(const Options& o, const uint8_t* w, int64_t bytes, int threads) {
    Pool pool(threads);
    std::atomic<int> sink{0};
    const Spread s = sample(o, [&] {
        pool.run([&](int i) {
            const int64_t lines = bytes / 256;
            const uint8_t* p = w + lines * i / threads * 256;
            const uint8_t* e = w + lines * (i + 1) / threads * 256;
            __m256i x = _mm256_setzero_si256();
            for (; p < e; p += 256)
                for (int k = 0; k < 256; k += 32)
                    x = _mm256_or_si256(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + k)));
            sink += _mm256_extract_epi32(x, 0);
        });
    });
    const double gb = static_cast<double>(bytes) / 1e9;
    std::printf("plain read     RAM  thr %d         | GB/s med %7.2f  min %7.2f  max %7.2f | other load %2.0f%% rejected %d\n",
                threads, gb / s.med, gb / s.max, gb / s.min, s.load * 100, s.rejected);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) { std::printf("%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--type") o.type = value();
        else if (a == "--isa") o.isa = value();
        else if (a == "--set") o.set = value();
        else if (a == "--threads") o.threads = std::atoi(value());
        else if (a == "--batch") o.batch = std::atoi(value());
        else if (a == "--reps") o.reps = std::max(1, std::atoi(value()));
        else if (a == "--ms") o.ms = std::atof(value());
        else if (a == "--quiet") o.quiet = std::atof(value());
        else if (a == "--mib") o.mib = std::atoll(value());
        else if (a == "--wait") o.wait = std::atof(value());
        else if (a == "--chunk") o.chunk = std::max<int64_t>(1, std::atoll(value()));
        else if (a == "--read") o.read = true;
        else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    if (o.threads < 0 || o.threads > 64 || o.batch < 0 || o.batch > kMaxBatch) {
        std::printf("threads must be 1..64 and batch 1..%d\n", kMaxBatch);
        return 2;
    }
    const CpuFeatures& f = cpu_features();
    std::printf("CPUID: avx2 %d, avx512 f/cd/bw/dq/vl %d, avx512_vnni %d | %d samples of >= %.0f ms\n", f.avx2,
                f.avx512, f.avx512_vnni, o.reps, o.ms);

    const auto threads = o.threads ? std::vector<int>{o.threads} : std::vector<int>{1, 2, 4, 8};
    const auto batches = o.batch ? std::vector<int>{o.batch} : std::vector<int>{1, 2, 4, 8};
    const int64_t bytes = std::max<int64_t>(o.mib, 32) << 20;
    uint8_t* w = allocate(bytes);
    for (Type t : {Type::Q1_0, Type::IQ1_S, Type::IQ1_M}) {
        if (!o.type.empty() && o.type != type_traits(t)->name) continue;
        fill(t, w, bytes);
        const int64_t experts = bytes / expert_bytes(t);
        std::printf("%s: %lld bytes per expert, RAM set = %lld experts\n", type_traits(t)->name, expert_bytes(t),
                    experts);
        if (o.read) {
            for (int n : threads) bench_read(o, w, bytes, n);
            o.read = false;
        }
        for (Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512}) {
            if (!o.isa.empty() && o.isa != isa_name(isa)) continue;
            for (const char* set : {"L2", "L3", "RAM"}) {
                if (!o.set.empty() && o.set != set) continue;
                for (int n : threads)
                    for (int b : batches) bench(o, t, isa, set, n, b, w, set[0] == 'R' ? experts : 1);
            }
        }
    }
    return 0;
}
