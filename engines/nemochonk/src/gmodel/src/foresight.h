// Internal. Chance that an expert named by the early router will be computed: a logistic regression learned
// while writing. Compared with fixed odds, tables, transitions between layers and perfect prediction by
// replaying recorded passes; it settles within a hundred tokens, so nothing is kept between two runs.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "eng/gops/route_entry.h"

namespace eng::gmodel {

class Foresight {
public:
    Foresight(int layers, int experts) : layers_(layers), experts_(experts), by_layer_(static_cast<std::size_t>(layers)), by_expert_(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts)) {}

    void begin(int layer) {
        layer_ = layer;
        if (layer == 1) ++clock_;
        seen_.clear();
    }
    // `row`: the candidates of one position, kRouteTop of them, best first. Remembers the case until settle().
    double chance(const gops::RouteEntry* row, int rank, int position) {
        const float border = 0.5f * (row[5].biased + row[6].biased), spread = std::max(row[0].biased - row[gops::kRouteTop - 1].biased, 1e-6f);
        float weight = 1e-6f;
        for (int k = 0; k < 6; ++k) weight += row[k].score;
        const float margin = (row[rank].biased - border) / spread;
        const Expert& e = expert(static_cast<int>(row[rank].expert));
        Case c{static_cast<int>(row[rank].expert), position, {1, 4 * margin, 4 * margin * std::fabs(margin), 6 * row[rank].score / weight - 1, std::exp(-std::fabs(6 * margin)),
                                                              std::log1p(e.use), e.last ? std::exp(-static_cast<float>(clock_ - e.last) / 8) : 0.f}, 0};
        const PerLayer& l = by_layer_[static_cast<std::size_t>(layer_)];
        float z = l.bias.w + l.slope.w * c.x[1] + 0.5f * e.own.w;
        for (int i = 0; i < kCommon; ++i) z += common_[i].w * c.x[i];
        c.p = 1 / (1 + std::exp(-std::clamp(z, -20.f, 20.f)));
        seen_.push_back(c);
        return c.p;
    }
    // `computed`: for each expert, bits of the positions that computed it.
    template <class Computed>
    void settle(int layer, const Computed& computed) {
        if (layer != layer_) return;
        PerLayer& l = by_layer_[static_cast<std::size_t>(layer)];
        for (const Case& c : seen_) {
            const float miss = c.p - static_cast<float>(computed[static_cast<std::size_t>(c.expert)] >> c.position & 1);
            for (int i = 0; i < kCommon; ++i) common_[i].step(miss * c.x[i]);
            l.bias.step(miss), l.slope.step(miss * c.x[1]);
            expert(c.expert).own.step(0.5f * miss);
        }
        for (int e = 0; e < experts_; ++e)
            if (computed[static_cast<std::size_t>(e)]) {
                Expert& x = expert(e);
                x.use = x.last ? x.use * std::pow(0.97f, static_cast<float>(clock_ - x.last)) + 1 : 1;
                x.last = clock_;
            }
        layer_ = -1;
    }

private:
    static constexpr int kCommon = 7;
    struct Weight {
        float w = 0, seen = 1;                    // seen: sum of the squared gradients, which slows it down
        void step(float gradient) { seen += gradient * gradient, w -= 0.5f * gradient / std::sqrt(seen); }
    };
    struct PerLayer { Weight bias, slope; };
    struct Expert { Weight own; float use = 0; std::uint32_t last = 0; };
    struct Case { int expert, position; float x[kCommon], p; };
    Expert& expert(int e) { return by_expert_[static_cast<std::size_t>(layer_) * static_cast<std::size_t>(experts_) + static_cast<std::size_t>(e)]; }

    int layers_, experts_, layer_ = -1;
    std::uint32_t clock_ = 0;
    std::array<Weight, kCommon> common_{};
    std::vector<PerLayer> by_layer_;
    std::vector<Expert> by_expert_;
    std::vector<Case> seen_;
};

}  // namespace eng::gmodel
