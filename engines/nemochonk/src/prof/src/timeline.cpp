#include "eng/prof/timeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#endif

namespace eng::prof {
std::int64_t now_ns() {
#ifdef _WIN32
    static const auto frequency = [] {
        LARGE_INTEGER value{};
        QueryPerformanceFrequency(&value);
        return value.QuadPart;
    }();
    LARGE_INTEGER ticks{};
    QueryPerformanceCounter(&ticks);
    if (frequency > 0) {
        const auto whole = ticks.QuadPart / frequency;
        const auto remainder = ticks.QuadPart % frequency;
        return whole * 1000000000 + static_cast<std::int64_t>(static_cast<double>(remainder) * 1e9 /
                                                              static_cast<double>(frequency));
    }
#endif
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
namespace {
enum class Kind { Span, Counter, Mark };
struct Event {
    NameId name;
    TrackId track;
    std::int64_t begin, end;
    std::uint64_t value;
    double number;
    Kind kind;
};
struct Buffer {
    std::vector<Event> events;
    std::atomic<std::size_t> written{0};
    std::atomic<std::uint64_t> lost{0};
    std::size_t index = 0;
    std::string label;
};
struct Recorder {
    std::mutex mutex;
    std::atomic<std::uint64_t> active{0};
    std::uint64_t epoch = 0;
    std::size_t capacity = 0;
    std::vector<std::shared_ptr<Buffer>> buffers;
    std::vector<std::string> names{""}, tracks{""};
    std::unordered_map<std::string, NameId> name_ids, track_ids;
};
Recorder recorder;
struct Local {
    std::uint64_t epoch = 0;
    std::shared_ptr<Buffer> buffer;
};
thread_local Local local;

std::string thread_label() {
#ifdef _WIN32
    PWSTR wide = nullptr;
    if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &wide)) && wide) {
        std::unique_ptr<wchar_t, decltype(&LocalFree)> owned(wide, &LocalFree);
        const int length = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
        if (length > 1) {
            std::string text(static_cast<std::size_t>(length), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wide, -1, text.data(), length, nullptr, nullptr);
            text.pop_back();
            return text;
        }
    }
#endif
    return {};
}

void append(Event event) {
    const auto epoch = recorder.active.load(std::memory_order_acquire);
    if (!epoch) return;
    if (local.epoch != epoch) {
        std::lock_guard lock(recorder.mutex);
        if (recorder.active.load(std::memory_order_relaxed) != epoch) return;
        try {
            auto buffer = std::make_shared<Buffer>();
            buffer->events.resize(recorder.capacity);
            buffer->index = recorder.buffers.size() + 1;
            buffer->label = thread_label();
            if (buffer->label.empty()) buffer->label = "Thread " + std::to_string(buffer->index);
            recorder.buffers.push_back(buffer);
            local = {epoch, std::move(buffer)};
        } catch (const std::bad_alloc&) {
            return;
        }
    }
    auto& buffer = *local.buffer;
    const auto index = buffer.written.load(std::memory_order_relaxed);
    if (index == buffer.events.size()) {
        buffer.lost.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    buffer.events[index] = event;
    buffer.written.store(index + 1, std::memory_order_release);
}
NameId intern(const char* text, std::vector<std::string>& values,
              std::unordered_map<std::string, NameId>& ids) {
    if (!text) throw std::invalid_argument("null trace name");
    std::lock_guard lock(recorder.mutex);
    if (const auto found = ids.find(text); found != ids.end()) return found->second;
    if (values.size() >= std::numeric_limits<NameId>::max()) throw std::length_error("too many trace names");
    const auto id = static_cast<NameId>(values.size());
    values.emplace_back(text);
    try { ids.emplace(values.back(), id); }
    catch (...) { values.pop_back(); throw; }
    return id;
}
struct Snapshot {
    std::vector<std::pair<std::shared_ptr<Buffer>, std::size_t>> buffers;
    std::vector<std::string> names, tracks;
};
Snapshot snapshot() {
    std::lock_guard lock(recorder.mutex);
    Snapshot out;
    out.names = recorder.names;
    out.tracks = recorder.tracks;
    for (const auto& buffer : recorder.buffers)
        out.buffers.emplace_back(buffer, buffer->written.load(std::memory_order_acquire));
    return out;
}
void quote(std::ostream& out, std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    out.put('"');
    for (char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        if (c == '"' || c == '\\') out.put('\\').put(raw);
        else if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
        else out.put(raw);
    }
    out.put('"');
}
double duration(const Event& e) { return std::max(0., static_cast<double>(e.end) - static_cast<double>(e.begin)); }
}
void start(std::size_t events_per_thread) {
    std::lock_guard lock(recorder.mutex);
    recorder.active.store(0, std::memory_order_release);
    recorder.buffers.clear();
    recorder.capacity = events_per_thread;
    if (++recorder.epoch == 0) ++recorder.epoch;
    recorder.active.store(recorder.epoch, std::memory_order_release);
}
void stop() {
    std::lock_guard lock(recorder.mutex);
    recorder.active.store(0, std::memory_order_release);
}
bool recording() { return recorder.active.load(std::memory_order_relaxed) != 0; }
NameId name(const char* text) { return intern(text, recorder.names, recorder.name_ids); }
TrackId track(const char* text) { return intern(text, recorder.tracks, recorder.track_ids); }
void span(NameId id, std::int64_t begin, std::int64_t end, std::uint64_t value, TrackId track_id) {
    append({id, track_id, begin, end, value, 0., Kind::Span});
}
void counter(NameId id, double value) {
    if (recording()) append({id, 0, now_ns(), 0, 0, value, Kind::Counter});
}
void mark(NameId id, std::uint64_t value) {
    if (recording()) append({id, 0, now_ns(), 0, value, 0., Kind::Mark});
}
std::uint64_t dropped() {
    std::lock_guard lock(recorder.mutex);
    std::uint64_t sum = 0;
    for (const auto& buffer : recorder.buffers) sum += buffer->lost.load(std::memory_order_relaxed);
    return sum;
}
std::vector<Summary> summarize() {
    const auto copy = snapshot();
    std::vector<std::vector<double>> grouped(copy.names.size());
    for (const auto& [buffer, count] : copy.buffers)
        for (std::size_t i = 0; i < count; ++i) {
            const auto& e = buffer->events[i];
            if (e.kind == Kind::Span && e.name < grouped.size()) grouped[e.name].push_back(duration(e) / 1000.);
        }
    std::vector<Summary> output;
    for (std::size_t i = 0; i < grouped.size(); ++i) {
        auto& us = grouped[i];
        if (us.empty()) continue;
        std::sort(us.begin(), us.end());
        const auto total = std::accumulate(us.begin(), us.end(), 0.);
        output.push_back({copy.names[i], static_cast<std::uint64_t>(us.size()), total / 1000.,
            total / static_cast<double>(us.size()), us[(us.size() - 1) / 2],
            us[(us.size() - 1) - (us.size() - 1) / 100], us.back()});
    }
    std::sort(output.begin(), output.end(), [](const auto& a, const auto& b) {
        return a.total_ms == b.total_ms ? a.name < b.name : a.total_ms > b.total_ms;
    });
    return output;
}
void export_trace(const std::filesystem::path& path) {
    const auto copy = snapshot();
    std::ofstream out(path, std::ios::binary);
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << "{\"traceEvents\":[";
    bool first = true;
    const auto begin = [&] { if (!std::exchange(first, false)) out.put(','); };
    const auto thread = [&](std::size_t id, const std::string& label) {
        begin();
        out << "{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":" << id << ",\"args\":{\"name\":";
        quote(out, label);
        out << "}}";
    };
    for (const auto& [buffer, count] : copy.buffers) {
        static_cast<void>(count);
        thread(buffer->index, buffer->label);
    }
    for (std::size_t i = 1; i < copy.tracks.size(); ++i) thread(copy.buffers.size() + i, copy.tracks[i]);
    for (const auto& [buffer, count] : copy.buffers) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& e = buffer->events[i];
            if (e.name >= copy.names.size() || (e.kind == Kind::Counter && !std::isfinite(e.number))) continue;
            begin();
            out << "{\"name\":";
            quote(out, copy.names[e.name]);
            const auto tid = e.track && e.track < copy.tracks.size() ? copy.buffers.size() + e.track : buffer->index;
            out << ",\"pid\":1,\"tid\":" << tid << ",\"ts\":" << static_cast<double>(e.begin) / 1000.;
            if (e.kind == Kind::Span) out << ",\"ph\":\"X\",\"dur\":" << duration(e) / 1000.;
            else if (e.kind == Kind::Counter) out << ",\"ph\":\"C\"";
            else out << ",\"ph\":\"i\",\"s\":\"t\"";
            out << ",\"args\":{\"value\":";
            if (e.kind == Kind::Counter) out << e.number; else out << e.value;
            out << "}}";
        }
    }
    out << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("could not write timeline trace");
}
}
