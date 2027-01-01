#pragma once
#include "eng/mem/expert_store.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <tuple>

namespace simulation {
using namespace eng::mem;
struct Time { double now = 0; };
inline std::byte pattern(eng::cache::ExpertId expert) {
    return static_cast<std::byte>((expert.layer * 31 + expert.expert * 17) & 255);
}
struct Disk final : eng::mem::Disk {
    struct Work { std::uint64_t id; eng::cache::ExpertId expert; std::byte* ptr; std::size_t cap; Urgency urgency; bool cancelled; };
    Time& time;
    std::deque<Work> pending;
    double throughput, latency, waited = 0;
    std::uint64_t bytes = 0, promotions = 0, failures = 0, requests = 0;
    std::uint64_t modeled_bytes = 0, fail_every = 0;
    Disk(Time& clock, double mb_s, double us) : time(clock), throughput(mb_s), latency(us) {}
    void read(std::uint64_t id, eng::cache::ExpertId expert, std::byte* slot, std::size_t capacity, Urgency urgency) override {
        if (reinterpret_cast<std::uintptr_t>(slot) % 4096 || capacity < 12)
            throw std::runtime_error("invalid simulated disk destination");
        pending.push_back({id, expert, slot, capacity, urgency, false});
        ++requests;
    }
    void set_urgency(std::uint64_t id, Urgency urgency) override {
        for (auto& item : pending) if (item.id == id) { item.urgency = urgency; ++promotions; }
    }
    void cancel(std::uint64_t id) override {
        for (auto& item : pending) if (item.id == id) item.cancelled = true;
    }
    bool next(Completion& result, std::uint32_t timeout) override {
        if (pending.empty() || !timeout) return false;
        auto found = pending.begin();
        for (auto it = pending.begin(); it != pending.end(); ++it)
            if (it->urgency <= found->urgency) found = it;
        const auto item = *found;
        pending.erase(found);
        const auto size = modeled_bytes ? modeled_bytes : item.cap;
        const auto delay = latency + static_cast<double>(size) / throughput;
        time.now += delay;
        waited += delay;
        bytes += size;
        const bool ok = !item.cancelled && (!fail_every || (requests + pending.size() + failures) % fail_every != 0);
        result = {item.id, ok, {0, 4, 8, 4, 4, 4}, ok ? "" : "simulated read failure"};
        if (ok) std::fill(item.ptr, item.ptr + item.cap, pattern(item.expert));
        else ++failures;
        return true;
    }
    void wake() override {}
};
struct Gpu final : eng::mem::Gpu {
    using SlotKey = std::pair<std::uint16_t, std::uint32_t>;
    struct Job { SlotKey key; const std::byte* source; Layout src, dst; };
    struct Batch { Fence fence; double finish; std::vector<Job> jobs; };
    Time& time;
    double throughput, latency, waited = 0;
    std::uint64_t bytes = 0, modeled_bytes = 0;
    std::vector<Job> staged;
    std::deque<Batch> batches;
    std::map<SlotKey, std::vector<std::byte>> populated;
    Fence issued = 0, complete = 0;
    Gpu(Time& clock, double mb_s, double us) : time(clock), throughput(mb_s), latency(us) {}
    void copy(const eng::cache::Slot& dest, const std::byte* source, const Layout& from, const Layout& to) override {
        staged.push_back({{dest.size_class, dest.index}, source, from, to});
    }
    Fence flush() override {
        const auto start = batches.empty() ? time.now : std::max(time.now, batches.back().finish);
        double delay = latency;
        for (const auto& job : staged) {
            const auto n = modeled_bytes ? modeled_bytes :
                static_cast<std::uint64_t>(job.src.gate_bytes) + job.src.up_bytes + job.src.down_bytes;
            bytes += n;
            delay += static_cast<double>(n) / throughput;
        }
        batches.push_back({++issued, start + delay, std::move(staged)});
        staged.clear();
        return issued;
    }
    Fence completed() override {
        while (!batches.empty() && batches.front().finish <= time.now) {
            const auto& job = batches.front();
            for (const auto& c : job.jobs) {
                auto& result = populated[c.key];
                result.resize(c.dst.down + c.dst.down_bytes);
                std::memcpy(result.data() + c.dst.gate, c.source + c.src.gate, c.src.gate_bytes);
                std::memcpy(result.data() + c.dst.up, c.source + c.src.up, c.src.up_bytes);
                std::memcpy(result.data() + c.dst.down, c.source + c.src.down, c.src.down_bytes);
            }
            complete = job.fence;
            batches.pop_front();
        }
        return complete;
    }
    void wait(Fence fence) override {
        if (fence > issued) throw std::runtime_error("unknown simulated fence");
        if (fence <= completed()) return;
        const auto found = std::find_if(batches.begin(), batches.end(), [&](const auto& item) { return item.fence == fence; });
        if (found == batches.end()) throw std::runtime_error("missing simulated fence");
        waited += std::max(0., found->finish - time.now);
        time.now = std::max(time.now, found->finish);
        completed();
    }
};
}
