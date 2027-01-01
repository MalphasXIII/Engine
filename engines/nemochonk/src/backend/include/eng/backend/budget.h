#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace eng::backend {

struct Machine {
    std::uint64_t vram_budget = 0;                // what the OS lets this process use now
    std::uint64_t ram_available = 0;              // physical memory free now
    std::uint32_t physical_cores = 0;
};
struct Needs {
    std::uint64_t vram_fixed_model = 0;           // GpuModel::vram_bytes for `context`
    std::uint64_t vram_per_token = 0;             // state growth with the context
    std::uint64_t vram_draft = 0, ram_draft = 0;  // 0 without a draft model
    std::uint64_t ram_fixed = 0;                  // embeddings, staging, Engram rows
    std::uint64_t experts_total = 0;              // bytes of all experts
};
struct Limits { std::uint64_t vram = 0, ram = 0; std::uint32_t context = 0, threads = 0; };   // 0 = automatic
struct Budget {
    std::uint64_t vram_experts = 0, ram_experts = 0;
    std::uint32_t context = 0, threads = 0;
    bool draft = false;
    std::vector<std::string> notes;               // choices worth showing, in plain words
};
// vram_fixed_model is the need for kLargestContext tokens; a smaller context gives back vram_per_token each.
inline constexpr std::uint32_t kLargestContext = 131072, kSmallestContext = 8192;

// Pure function. Throws core::Error(ENG_E_MEMORY) with the missing amount when the model cannot run.
Budget plan(const Machine& machine, const Needs& needs, const Limits& limits);

}  // namespace eng::backend
