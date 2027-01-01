#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

#include "eng/cache/cache.h"

namespace eng::cache {

struct TraceRecord {
    std::uint32_t pass = 0;
    std::uint16_t layer = 0;
    std::uint16_t positions = 0;
    std::vector<Selection> selections;
};

struct Trace {
    std::uint32_t layers = 0, experts = 0, k = 0;
    std::vector<TraceRecord> records;
};

Trace read_trace(const std::filesystem::path& path);   // throws std::runtime_error on any malformed file
void write_trace(const std::filesystem::path& path, const Trace& trace);

}  // namespace eng::cache
