#include "eng/backend/budget.h"

#include <algorithm>
#include <cstdio>

#include "eng/core/backend.h"

namespace eng::backend {

namespace {
constexpr std::uint64_t kGiB = 1ull << 30;
constexpr std::uint64_t kVramReserve = kGiB / 4, kSystemRam = 4 * kGiB, kVramForExperts = 4 * kGiB, kRamWithDraft = 16 * kGiB;

std::string gib(std::uint64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof text, "%.1f GiB", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return text;
}
std::uint64_t minus(std::uint64_t a, std::uint64_t b) { return a > b ? a - b : 0; }
}  // namespace

Budget plan(const Machine& machine, const Needs& needs, const Limits& limits) {
    Budget b;
    const std::uint64_t vram_free = minus(machine.vram_budget, kVramReserve), ram_free = minus(machine.ram_available, kSystemRam);
    const std::uint64_t vram = limits.vram ? std::min(limits.vram, vram_free) : vram_free;
    const std::uint64_t ram = limits.ram ? std::min(limits.ram, ram_free) : ram_free;
    if (limits.vram > vram_free) b.notes.push_back("Only " + gib(vram_free) + " of VRAM can be used, less than the limit asked for.");
    if (limits.ram > ram_free) b.notes.push_back("Only " + gib(ram_free) + " of RAM can be used, less than the limit asked for.");
    const auto fixed = [&](std::uint32_t context) {
        if (context >= kLargestContext) return needs.vram_fixed_model + std::uint64_t{context - kLargestContext} * needs.vram_per_token;
        return minus(needs.vram_fixed_model, std::uint64_t{kLargestContext - context} * needs.vram_per_token);
    };

    // Every layer must be able to hold its experts in RAM in the worst case (48 at a time, twice, in each
    // size class). An eighth of the experts is enough for the real model.
    const std::uint64_t ram_least = needs.experts_total / 8;
    bool draft = needs.vram_draft || needs.ram_draft;
    const auto place = [&] {                       // context, then what is left in VRAM
        const std::uint64_t used = draft ? needs.vram_draft : 0;
        std::uint32_t c = limits.context ? (limits.context + 15) / 16 * 16 : kLargestContext;
        if (!limits.context)
            while (c > kSmallestContext && vram < fixed(c) + used + std::min(kVramForExperts, needs.experts_total)) c /= 2;
        b.context = c;
        return vram >= fixed(c) + used;
    };
    bool fits = place();
    if (draft) {
        const std::uint64_t left = minus(ram, needs.ram_fixed + needs.ram_draft);
        if (left < std::min(kRamWithDraft, needs.experts_total)) {
            draft = false;
            b.notes.push_back("The draft model is off: it would leave only " + gib(left) + " of RAM to the experts.");
        } else if (!fits) {
            draft = false;
            b.notes.push_back("The draft model is off: there is not enough VRAM for it.");
        }
        if (!draft) fits = place();
    }
    const std::uint64_t vram_used = fixed(b.context) + (draft ? needs.vram_draft : 0);
    if (!fits)
        throw core::Error(ENG_E_MEMORY, "not enough VRAM: " + gib(vram_used) + " needed, " + gib(vram) + " usable, " + gib(vram_used - vram) + " missing");
    const std::uint64_t ram_used = needs.ram_fixed + (draft ? needs.ram_draft : 0);
    if (ram < ram_used + ram_least)
        throw core::Error(ENG_E_MEMORY, "not enough free RAM: " + gib(ram_used + ram_least) + " needed besides " + gib(kSystemRam) + " left to the system, " +
                                            gib(ram) + " usable, " + gib(ram_used + ram_least - ram) + " missing");
    if (!limits.context && b.context < kLargestContext)
        b.notes.push_back("The context is reduced to " + std::to_string(b.context) + " tokens to keep VRAM for the experts.");
    b.draft = draft;
    b.vram_experts = std::min(vram - vram_used, needs.experts_total);
    b.ram_experts = std::min(ram - ram_used, needs.experts_total);
    // With several positions per pass the kernels compute more than they read: the second thread of a core
    // helps (93 ms against 107 per pass). With one, it slows them down.
    b.threads = limits.threads ? limits.threads : std::max(machine.physical_cores, 1u) * (draft ? 2 : 1);
    return b;
}

}  // namespace eng::backend
