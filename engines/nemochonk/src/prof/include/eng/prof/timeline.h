#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace eng::prof {

std::int64_t now_ns();                           // QueryPerformanceCounter, in nanoseconds

using NameId = std::uint32_t;                    // 0 is never returned
using TrackId = std::uint32_t;                   // 0 = the calling thread

struct Summary {
    std::string name;
    std::uint64_t count = 0;
    double total_ms = 0, mean_us = 0, p50_us = 0, p99_us = 0, max_us = 0;
};

// One global recorder. Everything may be called from any thread.
void start(std::size_t events_per_thread = 1u << 18);   // clears previous events
void stop();                                             // keeps the events for export
bool recording();

NameId name(const char* text);                   // interned; same text, same id. Slow: call it once.
TrackId track(const char* text);                 // an extra line, for the GPU queues or the disk

// Finished interval. `value` is free: layer, bytes, expert count...
void span(NameId id, std::int64_t begin_ns, std::int64_t end_ns, std::uint64_t value = 0, TrackId track = 0);
void counter(NameId id, double value);           // at the current time
void mark(NameId id, std::uint64_t value = 0);

class Scope {
public:
    explicit Scope(NameId id, std::uint64_t value = 0)
        : id_(id), value_(value), begin_(recording() ? now_ns() : -1) {}
    ~Scope() { if (begin_ >= 0) span(id_, begin_, now_ns(), value_); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    void set_value(std::uint64_t v) { value_ = v; }

private:
    NameId id_;
    std::uint64_t value_;
    std::int64_t begin_;
};

std::uint64_t dropped();                         // events lost because a buffer was full
std::vector<Summary> summarize();                // spans, by decreasing total time
// Chrome trace event format (JSON), readable by Perfetto. Throws std::runtime_error on a write error.
void export_trace(const std::filesystem::path& path);

}  // namespace eng::prof
