#include "eng/par/pool.h"
#include <array>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
using namespace eng::par;
int main() try {
    for (int threads = 1; threads <= 8; ++threads) {
        Pool pool({threads, Pin::None, 5});
        std::array<int, 1000> data{};
        for (int grain : {1, 3, 32}) for (int count : {0, 1, 17, 256, 1000}) {
            data.fill(0);
            pool.for_each(count, [&](auto task, int worker) {
                if (worker < 0 || worker >= threads) throw std::runtime_error("invalid worker");
                ++data[static_cast<std::size_t>(task)];
            }, grain);
            for (int i = 0; i < count; ++i) if (data[i] != 1) return 1;
        }
        bool caught = false;
        try { pool.for_each(64, [](auto, auto) { throw std::invalid_argument("expected"); }); }
        catch (const std::invalid_argument&) { caught = true; }
        if (!caught) return 2;
        caught = false;
        try { pool.for_each(1, [&pool](auto, auto) { pool.for_each(1, [](auto, auto) {}); }); }
        catch (const std::logic_error&) { caught = true; }
        if (!caught) return 3;
    }
    Pool pool({4, Pin::None, 5});
    std::atomic<unsigned> sum{0};
    const auto count = [](void* argument, std::int64_t, int) {
        static_cast<std::atomic<unsigned>*>(argument)->fetch_add(1, std::memory_order_relaxed);
    };
    for (unsigned i = 0; i < 1000000; ++i) {
        pool.start(3, count, &sum);
        if (i % 1051 == 0) std::this_thread::sleep_for(std::chrono::microseconds(i % 11));
        pool.finish();
        if (sum.load(std::memory_order_relaxed) != (i + 1) * 3) return 4;
        if (i % 1231 == 0) pool.rest();
    }
    return 0;
} catch (...) { return 5; }
