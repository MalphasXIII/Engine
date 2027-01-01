#pragma once
#include <cstdint>

namespace eng::gops {

inline constexpr std::uint32_t kRouteTop = 16;    // candidates returned per position

struct RouteEntry {                               // by decreasing `biased`; equal values: lower expert first
    std::uint32_t expert = 0;
    float score = 0;                              // sqrt(softplus(logit)), without bias
    float biased = 0;                             // score + bias
};
static_assert(sizeof(RouteEntry) == 12);

}  // namespace eng::gops
