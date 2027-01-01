#include "live.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string_view>

namespace eng::nemo {
namespace {
constexpr auto kWatched = std::chrono::seconds(2), kFresh = std::chrono::seconds(2);
constexpr auto kPause = std::chrono::milliseconds(450);    // between two measures
constexpr std::size_t kCycles = 2, kSlices = 120;
// Highest rates of this machine, measured: bytes per microsecond.
constexpr double kVram = 281e3, kRam = 47.1e3, kPcie = 6.5e3;

double us(Live::Clock::time_point t) { return std::chrono::duration<double, std::micro>(t.time_since_epoch()).count(); }

struct Line {
    std::array<double, kSlices> busy{};
    double total = 0;                                      // microseconds, or bytes
    // `amount` spread evenly from a to b, both within the cycle [from, to].
    void add(double a, double b, double from, double to, double amount) {
        const double width = (to - from) / kSlices;
        const double a_ = std::max(a, from), b_ = std::min(b, to);
        if (!(b_ > a_) || !(width > 0)) return;
        const double each = amount / (b - a);
        total += each * (b_ - a_);
        const auto first = std::min(kSlices - 1, static_cast<std::size_t>((a_ - from) / width));
        for (std::size_t i = first; i < kSlices; ++i) {
            const double s = from + static_cast<double>(i) * width, e = s + width;
            if (s >= b_) break;
            busy[i] += each * std::max(0.0, std::min(b_, e) - std::max(a_, s));
        }
    }
};
using Spans = std::vector<std::pair<double, double>>;
// Time during which at least one is under way.
Line cover(Spans s, double from, double to) {
    Line out;
    std::sort(s.begin(), s.end());
    for (std::size_t i = 0; i < s.size();) {
        double a = s[i].first, b = s[i].second;
        for (++i; i < s.size() && s[i].first <= b; ++i) b = std::max(b, s[i].second);
        out.add(a, b, from, to, b - a);
    }
    return out;
}
}  // namespace

std::string Live::json(const std::vector<Fast::Event>& events, const std::vector<Cycle>& cycles, int threads) {
    enum { kCpu, kGpu, kVramAt, kRamAt, kDown, kUp, kTracks };
    enum { kDraft, kVerify, kChoose, kExpertsCard, kExpertsXeon, kCopies, kPick, kText, kSteps };
    std::array<Line, kTracks> track;
    std::array<Line, kSteps> step;
    if (cycles.empty()) return "null";
    double length = 0;
    const double n = static_cast<double>(cycles.size());
    for (const Cycle& c : cycles) {
        const double from = us(c.begin), to = us(c.end), all = to - from;
        if (!(all > 0)) return "null";
        length += all / n;
        // Means over the cycles: `scale` turns microseconds, or bytes, of a slice into its part of one.
        const auto put = [&](Line& to_, const Line& l, double most) {
            const double slice = all / kSlices * most;
            for (std::size_t i = 0; i < kSlices; ++i) to_.busy[i] += std::min(1.0, l.busy[i] / slice) / n;
            to_.total += l.total / n;
        };
        std::vector<Spans> workers(static_cast<std::size_t>(std::max(1, threads)));
        Spans card, choose, on_card, on_xeon, copies;
        Line vram, ram, down, up;
        for (const auto& e : events) {
            if (e.end <= from || e.begin >= to || !(e.end > e.begin)) continue;
            const std::pair<double, double> span{e.begin, e.end};
            const std::string_view lane = e.lane, what = e.what;
            if (lane == "card") {
                card.push_back(span);
                if (what == "experts") on_card.push_back(span);
            } else if (lane == "copies") copies.push_back(span);
            else if (lane.starts_with("xeon ")) {
                const auto w = static_cast<std::size_t>(std::atoi(e.lane.c_str() + 5));
                if (w < workers.size()) workers[w].push_back(span);
                on_xeon.push_back(span);
            } else if (lane == "driver") {
                if (what.starts_with("wait")) continue;
                workers[0].push_back(span);                // the thread that drives is also the first of the pool
                if (what == "route") choose.push_back(span);
                if (what == "move experts") copies.push_back(span);
            } else continue;
            vram.add(e.begin, e.end, from, to, static_cast<double>(e.vram));
            ram.add(e.begin, e.end, from, to, static_cast<double>(e.ram + e.to_card + e.from_card));
            down.add(e.begin, e.end, from, to, static_cast<double>(e.to_card));
            up.add(e.begin, e.end, from, to, static_cast<double>(e.from_card));
        }
        Line cpu;
        for (const auto& w : workers) {
            const Line l = cover(w, from, to);
            for (std::size_t i = 0; i < kSlices; ++i) cpu.busy[i] += l.busy[i];
            cpu.total += l.total;
        }
        put(track[kCpu], cpu, static_cast<double>(workers.size())), put(track[kGpu], cover(card, from, to), 1);
        put(track[kVramAt], vram, kVram), put(track[kRamAt], ram, kRam), put(track[kDown], down, kPcie), put(track[kUp], up, kPcie);
        const auto part = [&](int s, Clock::time_point a, Clock::time_point b) { Line l; l.add(us(a), us(b), from, to, us(b) - us(a)); put(step[static_cast<std::size_t>(s)], l, 1); };
        part(kDraft, c.begin, c.drafted), part(kVerify, c.drafted, c.verified), part(kPick, c.verified, c.picked), part(kText, c.picked, c.end);
        put(step[kChoose], cover(choose, from, to), 1), put(step[kExpertsCard], cover(on_card, from, to), 1);
        put(step[kExpertsXeon], cover(on_xeon, from, to), 1), put(step[kCopies], cover(copies, from, to), 1);
    }
    std::string s;
    char b[160];
    const auto busy = [&](const Line& l) {
        s += "\"busy\":[";
        for (std::size_t i = 0; i < kSlices; ++i) std::snprintf(b, sizeof b, i ? ",%.3g" : "%.3g", l.busy[i]), s += b;
        s += "]}";
    };
    std::snprintf(b, sizeof b, "{\"ms\":%.3f,\"cycles\":%zu,\"tracks\":[", length / 1e3, cycles.size()), s += b;
    static constexpr const char* tracks[] = {"cpu", "gpu", "vram", "ram", "pcie_down", "pcie_up"};
    static constexpr const char* steps[] = {"draft", "verify", "choose", "experts_gpu", "experts_cpu", "copies", "pick", "text"};
    const double most[] = {static_cast<double>(std::max(1, threads)), 1, kVram, kRam, kPcie, kPcie};
    for (std::size_t i = 0; i < kTracks; ++i) {
        std::snprintf(b, sizeof b, "%s{\"id\":\"%s\",\"load\":%.4f,\"computed\":%s,", i ? "," : "", tracks[i], std::min(1.0, track[i].total / (length * most[i])), i >= kVramAt ? "true" : "false"), s += b;
        busy(track[i]);
    }
    s += "],\"steps\":[";
    for (std::size_t i = 0; i < kSteps; ++i) {
        std::snprintf(b, sizeof b, "%s{\"id\":\"%s\",\"ms\":%.3f,", i ? "," : "", steps[i], step[i].total / 1e3), s += b;
        busy(step[i]);
    }
    return s + "]}";
}

std::string Live::read() {
    const auto now = Clock::now();
    asked_ = now.time_since_epoch().count(), ++reads_;
    const std::scoped_lock hold(lock_);
    return text_.empty() || now - at_ > kFresh ? "null" : text_;
}

void Live::before(Fast& fast) {
    if (on_ || broken_) return;
    const auto asked = asked_.load();
    if (!asked) return;
    const auto now = Clock::now();
    if (now - Clock::time_point(Clock::duration(asked)) > kWatched || now - last_ < kPause) return;
    cycles_.clear();
    on_ = fast.timeline(true);
    if (!on_) broken_ = true, (void)fast.timeline(false);  // the clock of the card cannot be read: no timeline
}

void Live::after(Fast& fast, const Cycle& c) {
    if (!on_) return;
    cycles_.push_back(c);
    if (cycles_.size() < kCycles) return;
    const auto events = fast.timeline();
    stop(fast);
    std::string text = json(events, cycles_, 8);
    const std::scoped_lock hold(lock_);
    text_ = std::move(text), at_ = Clock::now();
}

void Live::stop(Fast& fast) noexcept {
    if (!on_) return;
    on_ = false, last_ = Clock::now();
    try { (void)fast.timeline(false); } catch (...) {}
}

}  // namespace eng::nemo
