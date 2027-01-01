// Card time and bytes read per second of each shared matrix of the model, for 1 to 6 vectors. Every run
// uses another copy of the weights, so that the caches of the card cannot hold them.
#include <atomic>
#include <chrono>
#include <thread>

#include "../tests/gpu_test.h"
#include "eng/gops/dense.h"
#include "vk/keep_awake.h"

using namespace eng;
using namespace vkt;

int main(int argc, char** argv) {
    const Args args(argc, argv);
    auto dev = must(Device::create(device_options(args)), "device");
    auto k = must(Kernels::create(*dev), "kernels");
    auto awake = must(KeepAwake::create(*dev), "keep awake");   // without it the card lowers its clock and the times mean nothing
    std::atomic<bool> over{args.has("--no-awake")};
    std::thread keeper([&] { while (!over) awake->tick(), std::this_thread::sleep_for(std::chrono::milliseconds(2)); });
    struct Stop { std::atomic<bool>& over; std::thread& t; ~Stop() { over = true; t.join(); } } stop{over, keeper};
    auto run = must(gops::DenseRunner::create(*k, {64, 32ull << 20, 2}), "dense");
    struct Case { const char* name; WType t; uint32_t cols, rows, count; };
    const Case cases[] = {{"attn_q_b", WType::Q5_K, 1280, 32768, 1}, {"attn_output_a", WType::Q5_K, 4096, 1024, 8},
                          {"attn_output_b", WType::Q5_K, 8192, 5120, 1}, {"ffn_gate + ffn_up", WType::Q5_K, 5120, 2304, 2},
                          {"ffn_down", WType::Q5_K, 2304, 5120, 1}, {"attn_q_a", WType::Q8_0, 5120, 1280, 1},
                          {"attn_kv", WType::Q8_0, 5120, 512, 1}, {"router", WType::BF16, 5120, 384, 1},
                          {"output", WType::Q5_K, 5120, 129280, 1}, {"output, 2 bits", WType::IQ2_XXS, 5120, 129280, 1}};
    if (args.has("--placement")) {
        // The same product at several places of several buffers: how much the address alone changes the time.
        Rng r(5);
        for (int b = 0; b < 6; ++b) {
            Gpu g(*dev);
            for (const Case& c : {cases[2], cases[1], cases[4]}) {
                g.reset();
                const uint64_t bytes = wtype_row_bytes(c.t, c.cols) * c.rows;
                std::vector<uint8_t> w(bytes * c.count);
                random_weights(c.t, w.data(), w.size(), r);
                Floats x(size_t{4} * c.cols * c.count, 0.5f);
                const uint64_t gx = g.put(x), out = g.space(uint64_t{4} * c.rows * c.count * 4), aside = g.space(64);
                std::printf("buffer %d at %llx, %-14s us:", b, static_cast<unsigned long long>(g.mem.address()), c.name);
                for (uint64_t place = 0; place < 8; ++place) {
                    const uint64_t at = (32ull << 20) + place * (uint64_t{48} << 20) + (place % 2) * 4096;
                    std::memcpy(static_cast<char*>(g.up.mapped()) + at, w.data(), w.size());
                    g.puts.push_back({at, w.size()});
                    double best = 1;
                    for (int i = 0; i < 12; ++i) {
                        run->begin();
                        g.run([&](Cmd& cmd) {
                            for (int k = 0; k < 4; ++k) {
                                std::vector<gops::DenseRunner::Step> steps;
                                for (uint32_t j = 0; j < c.count; ++j)
                                    steps.push_back({{g.addr(at + j * bytes), c.t, c.rows, c.cols}, g.addr(gx + uint64_t{j} * 4 * c.cols * 4), g.addr(out + uint64_t{j} * 4 * c.rows * 4)});
                                if (auto s = run->record(cmd, Act::I8, 4, steps); !s.ok()) return s;
                                cmd.barrier();
                            }
                            return Status{};
                        }, aside, 16);
                        best = std::min(best, g.time / 4);
                    }
                    std::printf(" %5.0f", best * 1e6);
                }
                std::printf("\n");
            }
        }
        { over = true; keeper.join(); keeper = std::thread([] {}); return finish(*dev, args); }
    }
    constexpr uint32_t kMost = 6;
    const Act act = args.has("--float") ? Act::F32 : Act::I8;   // the kernels fed with rounded or with exact activations
    std::printf("%-20s %9s", "", "MB");
    for (uint32_t n = 1; n <= kMost; ++n) std::printf("   %u: us  GB/s", n);
    std::printf("\n");
    Rng r(5);
    for (const Case& c : cases) {
        const uint64_t bytes = wtype_row_bytes(c.t, c.cols) * c.rows;
        const uint32_t kCopies = c.rows > 100000 ? 1 : 6;
        Gpu g(*dev);
        std::vector<uint8_t> w(bytes);
        random_weights(c.t, w.data(), w.size(), r);
        std::vector<uint64_t> at;
        for (uint32_t i = 0; i < kCopies * c.count; ++i) at.push_back(g.put(w));
        Floats x(size_t{kMost} * c.cols * c.count);
        for (float& v : x) v = r.normal();
        const uint64_t gx = g.put(x), out = g.space(uint64_t{kMost} * c.rows * c.count * 4), aside = g.space(64);   // `aside`: what Gpu::run brings back
        std::printf("%-20s %9.2f", c.name, static_cast<double>(bytes * c.count) / 1e6);
        for (uint32_t n = 1; n <= kMost; ++n) {
            double best = 1;
            // All the copies one after the other in one submission: long enough for the card to keep its clocks.
            for (uint32_t i = 0; i < 12; ++i) {
                run->begin();
                g.run([&](Cmd& cmd) {
                    for (uint32_t copy = 0; copy < kCopies; ++copy) {
                        std::vector<gops::DenseRunner::Step> steps;
                        for (uint32_t j = 0; j < c.count; ++j)
                            steps.push_back({{g.addr(at[copy * c.count + j]), c.t, c.rows, c.cols}, g.addr(gx + uint64_t{j} * kMost * c.cols * 4),
                                             g.addr(out + uint64_t{j} * kMost * c.rows * 4)});
                        if (auto s = run->record(cmd, act, n, steps); !s.ok()) return s;
                        cmd.barrier();
                    }
                    return Status{};
                }, aside, 16);
                best = std::min(best, g.time / kCopies);
            }
            std::printf(" %7.0f %5.0f", best * 1e6, static_cast<double>(bytes * c.count) / best / 1e9);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    { over = true; keeper.join(); keeper = std::thread([] {}); return finish(*dev, args); }
}
