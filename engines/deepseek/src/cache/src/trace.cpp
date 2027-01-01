#include "eng/cache/trace.h"
#include <bit>
#include <cmath>
#include <cstdio>

#include <fstream>
#include <stdexcept>

namespace eng::cache {
namespace {
void require(bool valid) { if (!valid) throw std::runtime_error("invalid ERT1 trace"); }
std::uint32_t get(std::istream& f, unsigned size) {
    std::uint32_t out = 0;
    for (unsigned i = 0; i < size; ++i) {
        const auto digit = f.get();
        require(digit != EOF);
        out |= static_cast<std::uint32_t>(digit) << (8 * i);
    }
    return out;
}
void put(std::ostream& f, std::uint32_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i) f.put(static_cast<char>((value >> (8 * i)) & 255));
}
void validate(const Trace& t) {
    require(t.layers > 0 && t.layers <= 65535 && t.experts > 0 && t.experts <= 65535 &&
            t.k > 0 && t.k <= 48 && t.k <= t.experts);
}
void validate(const Trace& t, const TraceRecord& r) {
    require(r.layer < t.layers && r.positions > 0 && r.positions <= 8 &&
            r.selections.size() == r.positions * t.k && r.selections.size() <= 48);
    for (std::size_t i = 0; i < r.selections.size(); ++i) {
        const auto& s = r.selections[i];
        require(s.position == i / t.k && s.expert < t.experts && std::isfinite(s.weight) && s.weight >= 0);
        for (std::size_t j = i - i % t.k; j < i; ++j) require(r.selections[j].expert != s.expert);
    }
}
}
Trace read_trace(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    require(f.is_open() && get(f, 4) == 0x31545245);
    Trace t{get(f, 4), get(f, 4), get(f, 4), {}};
    validate(t);
    while (f.peek() != EOF) {
        TraceRecord r{get(f, 4), static_cast<std::uint16_t>(get(f, 2)), static_cast<std::uint16_t>(get(f, 2)), {}};
        require(r.positions > 0 && r.positions <= 8 && r.positions * t.k <= 48);
        for (unsigned p = 0; p < r.positions; ++p)
            for (unsigned k = 0; k < t.k; ++k)
                r.selections.push_back({static_cast<std::uint16_t>(get(f, 2)),
                    static_cast<std::uint8_t>(p), std::bit_cast<float>(get(f, 4))});
        validate(t, r);
        t.records.push_back(std::move(r));
    }
    require(!f.bad());
    return t;
}
void write_trace(const std::filesystem::path& path, const Trace& t) {
    validate(t);
    for (const auto& r : t.records) validate(t, r);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(f.is_open());
    put(f, 0x31545245, 4); put(f, t.layers, 4); put(f, t.experts, 4); put(f, t.k, 4);
    for (const auto& r : t.records) {
        put(f, r.pass, 4); put(f, r.layer, 2); put(f, r.positions, 2);
        for (const auto& s : r.selections) { put(f, s.expert, 2); put(f, std::bit_cast<std::uint32_t>(s.weight), 4); }
    }
    f.close();
    require(static_cast<bool>(f));
}
}
