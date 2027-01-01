// The timeline of the Live page: a few cycles are measured every half second, only while somebody looks.
#pragma once
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "eng/nemo/fast.h"

namespace eng::nemo {

class Live {
public:
    using Clock = std::chrono::steady_clock;
    struct Cycle { Clock::time_point begin, drafted, verified, picked, end; };

    // Any thread. Asks for measures during the next two seconds; JSON, "null" while there is none that recent.
    std::string read();
    std::uint64_t reads() const { return reads_.load(); }  // since the start

    // The thread that writes, around each cycle. Two cycles are measured, then the clocks are stopped again.
    void before(Fast& fast);
    void after(Fast& fast, const Cycle& c);
    void stop(Fast& fast) noexcept;                        // end of an answer, whatever happened

    static std::string json(const std::vector<Fast::Event>& events, const std::vector<Cycle>& cycles, int threads);

private:
    std::atomic<Clock::rep> asked_{0};
    std::atomic<std::uint64_t> reads_{0};
    bool on_ = false, broken_ = false;
    Clock::time_point last_{};
    std::vector<Cycle> cycles_;
    std::mutex lock_;
    std::string text_;                                     // under lock_, as at_
    Clock::time_point at_{};
};

}  // namespace eng::nemo
