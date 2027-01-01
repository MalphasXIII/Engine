#include "eng/par/pool.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <limits>
#include <optional>

#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace eng::par {
namespace {
thread_local bool in_task = false;
constexpr auto closed = std::uint64_t{1} << 31;
constexpr auto readers = closed - 1;
void pause() {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
void wait(std::atomic<std::uint32_t>& version, std::uint32_t expected) {
#ifdef _WIN32
    static_assert(sizeof(version) == sizeof(expected));
    WaitOnAddress(&version, &expected, sizeof(expected), INFINITE);
#else
    version.wait(expected, std::memory_order_acquire);
#endif
}
void wake(std::atomic<std::uint32_t>& version) {
#ifdef _WIN32
    WakeByAddressAll(&version);
#else
    version.notify_all();
#endif
}
void wake_one(std::atomic<std::uint32_t>& version) {
#ifdef _WIN32
    WakeByAddressSingle(&version);
#else
    version.notify_one();
#endif
}
}
std::vector<LogicalCpu> topology() {
    std::vector<LogicalCpu> out;
#ifdef _WIN32
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);
    std::vector<std::uint64_t> buffer((size + 7ULL) / 8);
    if (!size || !GetLogicalProcessorInformationEx(RelationProcessorCore,
        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &size)) return out;
    DWORD_PTR process = 0, system = 0;
    const bool restricted = GetActiveProcessorGroupCount() == 1 &&
        GetProcessAffinityMask(GetCurrentProcess(), &process, &system);
    std::uint16_t core = 0;
    auto* bytes = reinterpret_cast<const unsigned char*>(buffer.data());
    for (DWORD pos = 0; pos < size;) {
        const auto* r = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(bytes + pos);
        if (!r->Size || r->Size > size - pos) break;
        if (r->Relationship == RelationProcessorCore) {
            std::uint8_t smt = 0;
            for (WORD g = 0; g < r->Processor.GroupCount; ++g) {
                const auto& group = r->Processor.GroupMask[g];
                const auto mask = restricted ? group.Mask & process : group.Mask;
                for (unsigned bit = 0; bit < sizeof(mask) * 8; ++bit)
                    if (mask & (KAFFINITY{1} << bit))
                        out.push_back({group.Group, static_cast<std::uint8_t>(bit), core, smt++});
            }
            if (smt) ++core;
        }
        pos += r->Size;
    }
#else
    const auto count = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned i = 0; i < count && i < 65535; ++i)
        out.push_back({static_cast<std::uint16_t>(i / 64), static_cast<std::uint8_t>(i % 64), static_cast<std::uint16_t>(i), 0});
#endif
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.smt == b.smt ? a.core < b.core : a.smt < b.smt;
    });
    return out;
}
struct Pool::Impl {
    Config cfg;
    std::atomic<std::uint32_t> spin{0};
    std::atomic<bool> cascade{false};
    int count = 1;
    std::vector<std::thread> threads;
    alignas(64) std::atomic<std::uint32_t> version{0}, sleepers{0};
    alignas(64) std::atomic<std::uint64_t> gate{closed};
    alignas(64) std::atomic<std::int64_t> next{0};
    alignas(64) std::atomic<std::int64_t> remaining{0};
    alignas(64) std::atomic<bool> halted{false}, silent{false}, failed{false};
    bool outstanding = false;
    std::int64_t total = 0, grain = 1;
    TaskFn fn = nullptr;
    void* context = nullptr;
    std::exception_ptr error;
    ~Impl() {
        halted.store(true, std::memory_order_release);
        cascade.store(false);
        signal();
        for (auto& worker : threads) worker.join();
    }
    void signal() {
        version.fetch_add(1, std::memory_order_seq_cst);
        if (!sleepers.load(std::memory_order_seq_cst)) return;
        // Waking every worker takes the caller 100 to 200 microseconds: it wakes one, and each worker that was
        // asleep wakes two others before it starts.
        if (cascade.load(std::memory_order_relaxed)) wake_one(version);
        else wake(version);
    }
    void work(int worker) {
        while (!failed.load(std::memory_order_relaxed)) {
            auto begin = next.load(std::memory_order_relaxed);
            if (begin >= total) break;
            const auto block = std::min(grain, total - begin);
            if (!next.compare_exchange_weak(begin, begin + block, std::memory_order_relaxed)) continue;
            for (auto task = begin; task < begin + block; ++task) {
                if (failed.load(std::memory_order_relaxed)) return;
                in_task = true;
                try { fn(context, task, worker); }
                catch (...) {
                    if (!failed.exchange(true, std::memory_order_acq_rel)) error = std::current_exception();
                    in_task = false;
                    return;
                }
                in_task = false;
                remaining.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    void execute(std::uint32_t epoch, int worker) {
        auto admission = gate.load(std::memory_order_acquire);
        while ((admission >> 32) == epoch && !(admission & closed)) {
            if (!gate.compare_exchange_weak(admission, admission + 1, std::memory_order_acquire)) continue;
            work(worker);
            gate.fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
    }
    void worker(int index, std::optional<LogicalCpu> cpu) {
#ifdef _WIN32
        SetThreadDescription(GetCurrentThread(), L"Kroll inference worker");
        if (cpu) {
            const GROUP_AFFINITY affinity{KAFFINITY{1} << cpu->number, cpu->group, {0, 0, 0}};
            SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr);
        }
#else
        static_cast<void>(cpu);
#endif
        std::uint32_t observed = 0;
        while (!halted.load(std::memory_order_acquire)) {
            auto published = version.load(std::memory_order_seq_cst);
            if (published != observed) {
                observed = published;
                execute(observed, index);
                continue;
            }
            if (const auto us = spin.load(std::memory_order_relaxed); us && !silent.load(std::memory_order_relaxed)) {
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
                do {
                    for (int i = 0; i < 32; ++i) pause();
                    published = version.load(std::memory_order_relaxed);
                } while (published == observed && !silent.load(std::memory_order_relaxed) &&
                         std::chrono::steady_clock::now() < until);
                if (published != observed) continue;
            }
            sleepers.fetch_add(1, std::memory_order_seq_cst);
            if (version.load(std::memory_order_seq_cst) == observed && !halted.load(std::memory_order_acquire))
                wait(version, observed);
            sleepers.fetch_sub(1, std::memory_order_seq_cst);
            for (int i = 0; i < 2 && sleepers.load(std::memory_order_seq_cst); ++i) wake_one(version);
        }
    }
};

Pool::Pool(const Config& config) : impl_(std::make_unique<Impl>()) {
    if (config.threads < 0 || config.threads > 4096 || config.pin > Pin::Cores)
        throw std::invalid_argument("invalid thread pool configuration");
    auto& p = *impl_;
    p.cfg = config;
    p.spin.store(config.spin_us, std::memory_order_relaxed);
    const auto cpus = topology();
    p.count = config.threads ? config.threads :
        std::max(1, static_cast<int>(std::count_if(cpus.begin(), cpus.end(), [](auto c) { return c.smt == 0; })));
    p.threads.reserve(static_cast<std::size_t>(p.count - 1));
    for (int i = 1; i < p.count; ++i) {
        const auto index = static_cast<std::size_t>(i);
        const auto cpu = config.pin == Pin::Cores && index < cpus.size() ? std::optional(cpus[index]) : std::nullopt;
        p.threads.emplace_back([&p, i, cpu] { p.worker(i, cpu); });
    }
}
Pool::~Pool() {
    if (impl_->outstanding) {
        try { finish(); } catch (...) {}
    }
}
int Pool::size() const { return impl_->count; }
void Pool::start(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain) {
    auto& p = *impl_;
    if (in_task || p.outstanding) throw std::logic_error("thread pool is already executing work");
    if (tasks < 0 || !fn || grain < 1) throw std::invalid_argument("invalid thread pool job");
    p.outstanding = true;
    p.total = tasks; p.grain = grain; p.fn = fn; p.context = context;
    p.error = {};
    p.next.store(0, std::memory_order_relaxed);
    p.remaining.store(tasks, std::memory_order_relaxed);
    p.failed.store(false, std::memory_order_relaxed);
    if (!tasks) return;
    p.silent.store(false, std::memory_order_relaxed);
    const auto epoch = p.version.load(std::memory_order_relaxed) + 1;
    p.gate.store(static_cast<std::uint64_t>(epoch) << 32, std::memory_order_release);
    p.signal();
}
bool Pool::finished() const {
    const auto& p = *impl_;
    return p.remaining.load(std::memory_order_acquire) == 0 ||
        (p.failed.load(std::memory_order_acquire) && !(p.gate.load(std::memory_order_acquire) & readers));
}
void Pool::finish() {
    auto& p = *impl_;
    if (in_task || !p.outstanding) throw std::logic_error("no finishable thread pool job");
    p.work(0);
    p.gate.fetch_or(closed, std::memory_order_acq_rel);
    while (p.gate.load(std::memory_order_acquire) & readers) pause();
    p.outstanding = false;
    if (p.error) std::rethrow_exception(p.error);
}
void Pool::run(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain) {
    start(tasks, fn, context, grain);
    finish();
}
void Pool::set_spin(std::uint32_t us) { impl_->spin.store(us, std::memory_order_relaxed); }
void Pool::set_cascade(bool on) { impl_->cascade.store(on, std::memory_order_relaxed); }
void Pool::rest() { impl_->silent.store(true, std::memory_order_release); }
}
