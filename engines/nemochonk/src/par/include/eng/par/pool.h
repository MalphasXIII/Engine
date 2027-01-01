#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace eng::par {

struct LogicalCpu {
    std::uint16_t group = 0;         // Windows processor group
    std::uint8_t number = 0;         // inside the group
    std::uint16_t core = 0;          // physical core, 0-based
    std::uint8_t smt = 0;            // 0 = first logical processor of its core
};
std::vector<LogicalCpu> topology();  // sorted by smt, then core

enum class Pin : std::uint8_t { None, Cores };   // Cores: one logical processor per thread, in topology() order

struct Config {
    int threads = 0;                 // caller included; 0 = one per physical core
    Pin pin = Pin::Cores;            // never applied to the calling thread
    std::uint32_t spin_us = 50;      // active wait before a worker sleeps
};

// f(context, task, worker): task in [0, tasks), worker in [0, size()); the caller is worker 0.
using TaskFn = void (*)(void* context, std::int64_t task, int worker);

class Pool {
public:
    explicit Pool(const Config& config = {});    // throws std::invalid_argument or std::system_error
    ~Pool();                                     // waits for the running job
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int size() const;

    // Runs every task once and returns when all are finished. Tasks are taken in blocks of `grain`.
    void run(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain = 1);

    // The same in two halves: workers start at once, the caller may do something else, then finish()
    // helps with what is left and waits. Exactly one finish() per start().
    void start(std::int64_t tasks, TaskFn fn, void* context, std::int64_t grain = 1);
    void finish();
    bool finished() const;                       // all tasks of the started job are done; never blocks

    // Changes Config::spin_us. Waking a sleeping worker takes tens of microseconds. Any time.
    void set_spin(std::uint32_t us);
    // False: the caller wakes every worker by itself instead of the first one only.
    void set_cascade(bool on);
    // Workers sleep at once instead of spinning, until the next job.
    void rest();

    template <class F>
    void for_each(std::int64_t tasks, F&& f, std::int64_t grain = 1) {
        using Fn = std::remove_reference_t<F>;
        run(tasks, [](void* c, std::int64_t t, int w) { (*static_cast<Fn*>(c))(t, w); },
            const_cast<void*>(static_cast<const void*>(std::addressof(f))), grain);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::par
