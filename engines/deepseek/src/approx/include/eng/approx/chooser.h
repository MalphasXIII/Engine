#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "eng/cache/cache.h"
#include "eng/gops/route_entry.h"
#include "eng/mem/expert_store.h"

namespace eng::approx {

struct Config {
    std::uint8_t active = 6;                      // experts per position
    float route_scale = 1.5f;
    // Approximate mode only. All off by default: skipping alone is decided by the cache.
    float max_score_gap = 0;                      // replace when biased(absent) - biased(present) <= this; 0 = never
    std::uint8_t max_replaced = 2;                // per position
    bool renormalise = false;                     // give the weight of skipped experts to the others
};

struct Stats {
    std::uint64_t positions = 0, selected = 0, replaced = 0, skipped = 0;
    double replaced_weight = 0, skipped_weight = 0;   // shares of the total weight, summed over positions
};

// Turns the router's output into the experts to compute. One thread.
class Chooser {
public:
    explicit Chooser(const Config& config);       // throws std::invalid_argument
    void set_config(const Config& config);

    // top: npos rows of gops::kRouteTop entries. tiers: where each expert of the layer is now.
    // `out` is cleared, then filled position by position, by decreasing score.
    void choose(bool approximate, std::span<const gops::RouteEntry> top, std::uint32_t npos,
                std::span<const cache::Tier> tiers, std::vector<cache::Selection>& out);

    // After ExpertStore::begin: factor to apply to every remaining weight of each position.
    // 1 unless renormalise is on and something was skipped.
    void settle(std::span<const cache::Selection> chosen, std::span<const mem::Skipped> skipped,
                std::span<float, 8> factor);

    Stats stats() const;
    void reset_stats();

private:
    Config config_;
    Stats stats_;
    std::vector<std::uint8_t> wanted_;             // by expert
    std::vector<std::uint32_t> kept_;
};

}  // namespace eng::approx
