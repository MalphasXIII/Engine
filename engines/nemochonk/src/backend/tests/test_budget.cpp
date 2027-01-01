// Cases worked out by hand. Unit: GiB. The needs are those of the real model, rounded.
#include <cmath>
#include <cstdio>

#include "eng/backend/budget.h"
#include "eng/core/backend.h"

using namespace eng;
using namespace eng::backend;

static int failures = 0;
static constexpr std::uint64_t G = 1ull << 30;
static std::uint64_t g(double v) { return static_cast<std::uint64_t>(v * static_cast<double>(G)); }
static bool near(std::uint64_t a, double gib) { return std::fabs(static_cast<double>(a) / static_cast<double>(G) - gib) < 1e-6; }
#define CHECK(x) do { if (!(x)) std::printf("FAIL line %d: %s\n", __LINE__, #x), ++failures; } while (0)

static bool refused(const Machine& m, const Needs& n, const Limits& l, const char* word) {
    try { (void)plan(m, n, l); } catch (const core::Error& e) {
        return e.code() == ENG_E_MEMORY && std::string(e.what()).find(word) != std::string::npos && std::string(e.what()).find("missing") != std::string::npos;
    }
    return false;
}

int main() {
    const Machine pc{g(15.25), g(55), 4};
    Needs n;
    n.vram_fixed_model = g(8), n.vram_per_token = G / 65536, n.ram_fixed = g(1), n.experts_total = g(96);   // 2 GiB of state at 131072
    {   // 1. the target machine
        const Budget b = plan(pc, n, {});
        CHECK(b.context == 131072 && b.threads == 4 && !b.draft && b.notes.empty());
        CHECK(near(b.vram_experts, 15.25 - .25 - 8) && near(b.ram_experts, 55 - 4 - 1));
    }
    {   // 2. less VRAM: 10.75 usable, 2.75 left at 131072, 3.75 at 65536, 4.25 at 32768
        const Budget b = plan({g(11), g(55), 4}, n, {});
        CHECK(b.context == 32768 && near(b.vram_experts, 4.25) && b.notes.size() == 1);
    }
    {   // 3. the smallest automatic context is 8192: need 6.125
        const Budget b = plan({g(8), g(55), 4}, n, {});
        CHECK(b.context == 8192 && near(b.vram_experts, 7.75 - 6.125));
    }
    CHECK(refused({g(6), g(55), 4}, n, {}, "VRAM"));                  // 4. 5.75 usable, 6.125 needed
    CHECK(refused({0, g(55), 4}, n, {}, "VRAM"));                     // 5. no VRAM at all
    CHECK(refused({g(15.25), g(16.9), 4}, n, {}, "RAM"));             // 6. 12.9 usable, 1 + 12 needed
    CHECK(near(plan({g(15.25), g(17), 4}, n, {}).ram_experts, 12));   // 7. just enough
    CHECK(refused({g(15.25), g(5), 4}, n, {}, "RAM"));                // 8. less than the share of the system
    {   // 9. VRAM limit
        const Budget b = plan(pc, n, {g(12), 0, 0, 0});
        CHECK(b.context == 131072 && near(b.vram_experts, 4));
    }
    {   // 10. RAM limit
        const Budget b = plan(pc, n, {0, g(20), 0, 0});
        CHECK(near(b.ram_experts, 19) && b.notes.empty());
    }
    {   // 11. limits above what is free: brought back, with a note each
        const Budget b = plan(pc, n, {g(24), g(100), 0, 0});
        CHECK(near(b.vram_experts, 7) && near(b.ram_experts, 50) && b.notes.size() == 2);
    }
    {   // 12. imposed context, rounded up to 16, even if few experts fit
        const Budget b = plan({g(11), g(55), 4}, n, {0, 0, 131060, 0});
        CHECK(b.context == 131072 && near(b.vram_experts, 2.75) && b.notes.empty());
    }
    {   // 13. a context above the usual one costs more
        const Budget b = plan(pc, n, {0, 0, 262144, 0});
        CHECK(b.context == 262144 && near(b.vram_experts, 5));
    }
    CHECK(refused({g(8), g(55), 4}, n, {0, 0, 131072, 0}, "VRAM"));   // 14. imposed context that does not fit
    CHECK(plan(pc, n, {0, 0, 0, 3}).threads == 3);                    // 15. threads
    CHECK(plan({g(15.25), g(55), 0}, n, {}).threads == 1);            // 16. unknown number of cores
    Needs d = n;
    d.vram_draft = g(1.5), d.ram_draft = g(6);
    {   // 17. with a draft model
        const Budget b = plan(pc, d, {});
        CHECK(b.draft && near(b.vram_experts, 5.5) && near(b.ram_experts, 44));
    }
    {   // 18. dropped: 26 - 4 - 7 = 15 GiB of RAM for the experts
        const Budget b = plan({g(15.25), g(26), 4}, d, {});
        CHECK(!b.draft && near(b.vram_experts, 7) && near(b.ram_experts, 21) && b.notes.size() == 1);
    }
    {   // 19. dropped for lack of VRAM: 6.75 usable, 6.125 without it
        const Budget b = plan({g(7), g(55), 4}, d, {});
        CHECK(!b.draft && b.context == 8192 && near(b.vram_experts, .625));
    }
    {   // 20. a small model fits whole
        Needs s;
        s.vram_fixed_model = g(1), s.experts_total = g(2);
        const Budget b = plan(pc, s, {});
        CHECK(near(b.vram_experts, 2) && near(b.ram_experts, 2) && b.context == 131072);
    }
    std::printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
    return failures != 0;
}
