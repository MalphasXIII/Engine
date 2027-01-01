#pragma once
#include <cstdint>
#include <memory>

namespace eng::cpuexp {

// Second copies of the experts the processor needs most, in a layout it computes 1.3 to 1.5 times faster than
// IQ1_S (cpuexp_wide_bench), with exactly the same results: the codebook indices are replaced by the weights, 2 bits
// each, for 54 % more bytes. A thread of its own fills them. Everything else is called by one thread.
class Prepared {
public:
    struct Config {
        std::uint32_t dim = 5120, ffn = 2304;      // multiples of 256
        int layers = 40, experts = 384;
        std::uint64_t bytes = 0;                   // for all the copies
        int per_pass = 40;                         // copies made between two pass()
    };
    struct Source {                                // the three IQ1_S matrices, and what tells that they are still there
        const std::uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
        const void* data = nullptr;
        std::uint32_t generation = 0;
    };
    static bool supported();                       // needs AVX-512
    static std::uint64_t expert_bytes(std::uint32_t dim, std::uint32_t ffn);

    explicit Prepared(const Config& config);       // throws std::bad_alloc, std::invalid_argument
    ~Prepared();
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;

    // Gate, up and down, each at plane(k) from here; nullptr when there is no copy.
    const std::uint8_t* find(int layer, int expert) const;
    std::uint64_t plane(int k) const;

    void pass();                                   // once per pass: older needs count for less
    void needed(int layer, int expert);            // the expert had to be computed outside VRAM
    // True when a copy of this expert is worth more than the least useful one, and the thread is free.
    bool wants(int layer, int expert) const;
    // Starts the copy. No computation may be using a copy: the least useful one is overwritten.
    void prepare(int layer, int expert, const Source& source);
    // A copy that has just been made: the caller then says whether its source stayed in place all along.
    bool finished(int& layer, int& expert, Source& source) const;
    void accept(bool still_there);

    std::uint32_t count() const;
    std::uint64_t made() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::cpuexp
