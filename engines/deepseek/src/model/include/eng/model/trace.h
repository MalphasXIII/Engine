// Routing trace in the ERT1 format (docs/contracts/1_CONTRAT_cache_experts_CPP.md, section 6).
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>

#include "eng/model/transformer.h"

namespace eng::model {

// Attach with: model.hooks().routing = [&](const RoutingEvent& e) { trace.add(e); };
class RoutingTrace {
public:
    static constexpr std::int64_t kMaxPositions = 8;  // per pass, imposed by the format

    // Throws std::runtime_error when the file cannot be created.
    RoutingTrace(const std::filesystem::path& file, const Config& config);
    // Writes one record. A new pass starts whenever the layer does not increase. Throws
    // std::invalid_argument when the pass has more than kMaxPositions positions.
    void add(const RoutingEvent& event);
    // Throws std::runtime_error when anything could not be written.
    void close();

private:
    std::ofstream out_;
    std::uint32_t pass_ = 0;
    int last_layer_ = -1;
};

}  // namespace eng::model
