#include "eng/par/pool.h"
#include <algorithm>
#include <atomic>

#include <chrono>
#include <cmath>
#include <iostream>
#include <thread>
using namespace eng::par;
using Clock = std::chrono::steady_clock;
int main() {
    for (const auto cpu : topology())
        std::cout << "group " << cpu.group << " cpu " << +cpu.number << " core " << cpu.core << " smt " << +cpu.smt << '\n';
    for (int threads = 1; threads <= 8; ++threads) {
        Pool p({threads, Pin::Cores, 50});
        for (bool sleeping : {false, true}) {
            std::vector<double> samples;
            for (int i = 0; i < 1000; ++i) {
                if (sleeping) { p.rest(); std::this_thread::sleep_for(std::chrono::microseconds(150)); }
                const auto start = Clock::now();
                p.for_each(threads, [](auto, auto) { std::atomic_signal_fence(std::memory_order_seq_cst); });
                samples.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
            }
            std::sort(samples.begin(), samples.end());
            std::cout << "threads " << threads << " resting " << sleeping << " p50 us " << samples[499]
                << " p99 us " << samples[989] << '\n';
        }
        for (int blocks : {8, 32, 128}) for (bool uneven : {false, true}) {
            std::vector<double> result(static_cast<std::size_t>(blocks));
            const auto start = Clock::now();
            p.for_each(blocks, [&](auto index, auto) {
                double sum = 0;
                const auto length = 20000 / blocks * (uneven && index % 8 == 0 ? 8 : 1);
                for (int i = 1; i <= length; ++i) sum += std::sqrt(static_cast<double>(i) + static_cast<double>(index));
                result[static_cast<std::size_t>(index)] = sum;
            });
            std::cout << "threads " << threads << " blocks " << blocks << " uneven " << uneven << " us "
                << std::chrono::duration<double, std::micro>(Clock::now() - start).count() << " sample " << result[0] << '\n';
        }
    }
}
