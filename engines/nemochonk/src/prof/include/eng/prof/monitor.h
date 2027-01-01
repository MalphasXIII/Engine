#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace eng::prof {

struct Luid {                                    // adapter identity, as given by Vulkan and DXGI
    std::uint32_t low = 0;
    std::int32_t high = 0;
    friend bool operator==(const Luid&, const Luid&) = default;
};

struct Sample {                                  // empty = not measured
    std::int64_t time_ns = 0;
    std::optional<double> cpu_percent;           // whole machine, 0..100
    std::optional<double> process_cpu_percent;   // this process, 100 = every logical processor busy
    std::optional<std::uint64_t> ram_used, ram_total, process_private_bytes;
    std::optional<std::uint64_t> vram_used, vram_total;           // dedicated, all processes
    std::optional<std::uint64_t> process_vram_used, process_vram_budget;
    std::optional<double> gpu_percent;           // busiest engine of the adapter, 0..100
    std::optional<double> gpu_compute_percent, gpu_copy_percent;
    std::optional<double> process_read_bytes_per_s;   // file reads of this process
};

struct Adapter {
    Luid luid;
    std::string name;
    std::uint64_t vram_total = 0;
};
std::vector<Adapter> adapters();                 // hardware adapters only

class Monitor {
public:
    // Samples on its own low-cost thread. period_ms in 100..10000.
    explicit Monitor(Luid adapter, std::uint32_t period_ms = 500);
    ~Monitor();
    Monitor(const Monitor&) = delete;
    Monitor& operator=(const Monitor&) = delete;
    Sample latest() const;                       // any thread, never waits for a measurement
    std::vector<std::string> problems() const;   // what cannot be measured, and why

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::prof
