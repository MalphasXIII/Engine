#include "eng/model/trace.h"

#include <stdexcept>

namespace eng::model {

namespace {

template <class T>
void put(std::ofstream& out, T v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof v);
}

}  // namespace

RoutingTrace::RoutingTrace(const std::filesystem::path& file, const Config& config) : out_(file, std::ios::binary) {
    if (!out_) throw std::runtime_error("cannot create " + gguf::path_text(file));
    out_.write("ERT1", 4);
    put(out_, static_cast<std::uint32_t>(config.n_layers));
    put(out_, static_cast<std::uint32_t>(config.n_experts));
    put(out_, static_cast<std::uint32_t>(config.n_active));
}

void RoutingTrace::add(const RoutingEvent& e) {
    if (e.positions > kMaxPositions) throw std::invalid_argument("a routing trace takes passes of at most 8 positions");
    if (last_layer_ >= 0 && e.layer <= last_layer_) ++pass_;
    last_layer_ = e.layer;
    put(out_, pass_);
    put(out_, static_cast<std::uint16_t>(e.layer));
    put(out_, static_cast<std::uint16_t>(e.positions));
    for (std::size_t i = 0; i < e.experts.size(); ++i) {
        put(out_, static_cast<std::uint16_t>(e.experts[i]));
        put(out_, e.weights[i]);
    }
}

void RoutingTrace::close() {
    out_.close();
    if (!out_) throw std::runtime_error("the routing trace could not be written entirely");
}

}  // namespace eng::model
