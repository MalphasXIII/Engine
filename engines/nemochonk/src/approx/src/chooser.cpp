#include "eng/approx/chooser.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace eng::approx {

namespace {
constexpr std::uint32_t kTop = gops::kRouteTop, kPositions = 8;

// Weights as model::route computes them: same order of the sum, same rounding.
double divisor(const gops::RouteEntry* row, const std::uint8_t* pick, std::uint32_t n) {
    if (n == 1) return 1;
    double sum = 1e-20;
    for (std::uint32_t i = 0; i < n; ++i) sum += row[pick[i]].score;
    return sum;
}
}  // namespace

Chooser::Chooser(const Config& config) { set_config(config); }

void Chooser::set_config(const Config& c) {
    if (c.active < 1 || c.active > kTop || !std::isfinite(c.route_scale) || c.route_scale <= 0 || !(c.max_score_gap >= 0))
        throw std::invalid_argument("approx: bad settings");
    config_ = c;
}

void Chooser::choose(bool approximate, std::span<const gops::RouteEntry> top, std::uint32_t npos,
                     std::span<const cache::Tier> tiers, std::vector<cache::Selection>& out) {
    if (npos < 1 || npos > kPositions || top.size() < std::size_t{npos} * kTop) throw std::invalid_argument("approx: bad positions");
    const std::uint32_t n = config_.active;
    std::uint8_t pick[kPositions][kTop];           // indices in the row, ascending
    for (std::uint32_t p = 0; p < npos; ++p)
        for (std::uint32_t i = 0; i < n; ++i) pick[p][i] = static_cast<std::uint8_t>(i);

    if (approximate && config_.max_score_gap > 0) {
        const auto absent = [&](const gops::RouteEntry& e) { return tiers[e.expert] == cache::Tier::Disk; };
        wanted_.assign(tiers.size(), 0);           // absent experts that some position will load anyway
        // An expert that one position cannot replace is wanted, and then nobody replaces it. The set only
        // grows, and each round starts again from it, so the order of the positions does not matter.
        for (bool changed = true; changed;) {
            changed = false;
            kept_.clear();
            for (std::uint32_t p = 0; p < npos; ++p) {
                const gops::RouteEntry* row = &top[std::size_t{p} * kTop];
                std::uint8_t order[kTop];          // absent experts, smallest score first
                std::uint32_t missing = 0;
                for (std::uint32_t i = 0; i < n; ++i) {
                    pick[p][i] = static_cast<std::uint8_t>(i);
                    if (absent(row[i]) && !wanted_[row[i].expert]) order[missing++] = static_cast<std::uint8_t>(i);
                }
                std::sort(order, order + missing, [&](std::uint8_t a, std::uint8_t b) {
                    return row[a].score != row[b].score ? row[a].score < row[b].score : a > b;
                });
                std::uint32_t replaced = 0, next = n;
                for (std::uint32_t k = 0; k < missing; ++k) {
                    while (next < kTop && absent(row[next])) ++next;
                    if (replaced < config_.max_replaced && next < kTop &&
                        row[order[k]].biased - row[next].biased <= config_.max_score_gap) {
                        pick[p][order[k]] = static_cast<std::uint8_t>(next++);
                        ++replaced;
                    } else {
                        kept_.push_back(row[order[k]].expert);
                    }
                }
            }
            for (const std::uint32_t e : kept_)
                if (!wanted_[e]) wanted_[e] = 1, changed = true;
        }
    }

    out.clear();
    for (std::uint32_t p = 0; p < npos; ++p) {
        const gops::RouteEntry* row = &top[std::size_t{p} * kTop];
        std::uint8_t exact[kTop];
        for (std::uint32_t i = 0; i < n; ++i) exact[i] = static_cast<std::uint8_t>(i);
        const double total = divisor(row, exact, n);
        for (std::uint32_t i = 0; i < n; ++i)
            if (pick[p][i] != i) ++stats_.replaced, stats_.replaced_weight += row[i].score / total;
        std::sort(pick[p], pick[p] + n);
        const double sum = divisor(row, pick[p], n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const gops::RouteEntry& e = row[pick[p][i]];
            out.push_back({static_cast<std::uint16_t>(e.expert), static_cast<std::uint8_t>(p), static_cast<float>(e.score / sum * config_.route_scale)});
        }
    }
    stats_.positions += npos;
    stats_.selected += std::uint64_t{npos} * n;
}

void Chooser::settle(std::span<const cache::Selection> chosen, std::span<const mem::Skipped> skipped, std::span<float, 8> factor) {
    double all[kPositions] = {}, lost[kPositions] = {};
    for (const cache::Selection& s : chosen) {
        all[s.position & 7] += s.weight;
        for (const mem::Skipped& k : skipped)
            if (k.expert == s.expert && (k.skip_mask >> s.position & 1)) lost[s.position & 7] += s.weight, ++stats_.skipped;
    }
    for (std::uint32_t p = 0; p < kPositions; ++p) {
        factor[p] = 1;
        if (lost[p] <= 0 || all[p] <= 0) continue;
        stats_.skipped_weight += lost[p] / all[p];
        const double kept = all[p] - lost[p];
        if (config_.renormalise && kept > all[p] * 1e-9) factor[p] = static_cast<float>(all[p] / kept);
    }
}

Stats Chooser::stats() const { return stats_; }
void Chooser::reset_stats() { stats_ = {}; }

}  // namespace eng::approx
