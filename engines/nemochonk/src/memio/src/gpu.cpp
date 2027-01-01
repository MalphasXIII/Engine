#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "eng/memio/memio.h"

namespace eng::memio {

namespace {
void must(const vk::Status& s, const char* what) {
    if (!s.ok()) throw std::runtime_error(std::string(what) + ": " + s.msg);
}
}  // namespace

struct ExpertGpu::Impl {
    struct Class {
        std::uint64_t stride = 0;
        std::uint32_t per_buffer = 0;
        std::vector<vk::Buffer> buffers;
    };
    struct Task {                                  // a copy, or a flush when fence != 0
        cache::Slot to_slot;
        const std::byte* source = nullptr;
        mem::Layout from, to;
        mem::Fence fence = 0;
    };
    struct Point {
        mem::Fence fence;
        vk::Ticket ticket;
        bool known, copy;                          // known: submitted, the ticket is valid
    };
    vk::Device& dev;
    std::vector<Class> classes;
    std::uint64_t bytes = 0;
    std::optional<vk::Transfers> transfers;        // used by the worker only

    std::mutex mu;
    std::condition_variable work, submitted;
    std::deque<Task> tasks;
    std::deque<Point> points;                      // unfinished fences, ascending
    std::string error;
    bool stop = false;
    mem::Fence last = 0, reached = 0;
    vk::Ticket visible;
    std::thread worker;

    explicit Impl(vk::Device& d) : dev(d) {}

    vk::Status upload(const Task& t) {
        Class& c = classes[t.to_slot.size_class];
        vk::Buffer& b = c.buffers[t.to_slot.index / c.per_buffer];
        const std::uint64_t base = t.to_slot.index % c.per_buffer * c.stride;
        const std::uint32_t from[3] = {t.from.gate, t.from.up, t.from.down}, to[3] = {t.to.gate, t.to.up, t.to.down};
        const std::uint32_t size[3] = {t.to.gate_bytes, t.to.up_bytes, t.to.down_bytes};
        for (int p = 0; p < 3; ++p)
            if (auto s = transfers->upload(b, base + to[p], t.source + from[p], size[p]); !s.ok()) return s;
        return {};
    }

    void run() {
        std::unique_lock l(mu);
        for (;;) {
            work.wait(l, [&] { return stop || !tasks.empty(); });
            if (tasks.empty()) return;
            const Task t = tasks.front();
            tasks.pop_front();
            if (!error.empty()) continue;
            l.unlock();
            vk::Status s;
            vk::Ticket ticket;
            if (t.fence) {
                auto r = transfers->flush();
                if (r.ok()) ticket = *r; else s = r.status();
            } else {
                s = upload(t);
            }
            l.lock();
            if (!s.ok()) error = "copy to VRAM failed: " + s.msg;
            else if (t.fence)
                for (Point& p : points)
                    if (p.fence == t.fence) p.ticket = ticket, p.known = true;
            if (t.fence || !error.empty()) submitted.notify_all();
        }
    }
    void pass(const Point& p) {
        reached = p.fence;
        if (p.copy && p.ticket.value) visible = p.ticket;
    }
};

ExpertGpu::ExpertGpu(vk::Device& device, const cache::Config& config, std::uint64_t staging_bytes) : impl_(std::make_unique<Impl>(device)) {
    Impl& d = *impl_;
    const cache::Cache plan(config);
    for (std::uint16_t c = 0; c < plan.size_class_count(); ++c) {
        Impl::Class k;
        k.stride = (std::uint64_t{plan.slot_bytes(c)} + 255) / 256 * 256;
        const std::uint32_t count = plan.slot_count(cache::Tier::Vram, c);
        const std::uint64_t largest = std::min<std::uint64_t>({device.info().max_buffer, device.info().max_allocation, 2ull << 30});
        k.per_buffer = static_cast<std::uint32_t>(largest / k.stride);
        for (std::uint32_t done = 0; done < count; done += k.per_buffer) {
            const std::uint64_t size = std::min(k.per_buffer, count - done) * k.stride;
            auto b = device.buffer(size, vk::Memory::Device, "experts");
            must(b.status(), "VRAM for the experts");
            k.buffers.push_back(std::move(*b));
            d.bytes += size;
        }
        d.classes.push_back(std::move(k));
    }
    const std::uint32_t slots = 8;
    auto t = vk::Transfers::create(device, slots, std::max<std::uint64_t>(staging_bytes / slots, 1 << 20));
    must(t.status(), "staging memory");
    d.transfers.emplace(std::move(*t));
    d.worker = std::thread([&d] { d.run(); });
}

ExpertGpu::~ExpertGpu() {
    {
        std::lock_guard l(impl_->mu);
        impl_->stop = true;
    }
    impl_->work.notify_all();
    impl_->worker.join();                          // finishes the queued copies
    impl_->transfers.reset();                      // waits for its submissions
}

void ExpertGpu::copy(const cache::Slot& destination, const std::byte* source, const mem::Layout& from, const mem::Layout& to) {
    Impl& d = *impl_;
    if (destination.tier != cache::Tier::Vram || destination.size_class >= d.classes.size()) throw std::invalid_argument("not a VRAM slot");
    {
        std::lock_guard l(d.mu);
        if (!d.error.empty()) throw std::runtime_error(d.error);
        d.tasks.push_back({destination, source, from, to, 0});
    }
    d.work.notify_one();
}

mem::Fence ExpertGpu::flush() {
    Impl& d = *impl_;
    mem::Fence f;
    {
        std::lock_guard l(d.mu);
        if (!d.error.empty()) throw std::runtime_error(d.error);
        f = ++d.last;
        d.points.push_back({f, {}, false, true});
        d.tasks.push_back({});
        d.tasks.back().fence = f;
    }
    d.work.notify_one();
    return f;
}

mem::Fence ExpertGpu::note(vk::Ticket ticket) {
    Impl& d = *impl_;
    std::lock_guard l(d.mu);
    d.points.push_back({++d.last, ticket, true, false});
    return d.last;
}

mem::Fence ExpertGpu::completed() {
    Impl& d = *impl_;
    std::lock_guard l(d.mu);
    while (!d.points.empty() && d.points.front().known && !d.dev.lost() && d.dev.done(d.points.front().ticket)) {
        d.pass(d.points.front());
        d.points.pop_front();
    }
    return d.reached;
}

void ExpertGpu::wait(mem::Fence fence) {
    Impl& d = *impl_;
    std::unique_lock l(d.mu);
    if (fence > d.last) throw std::runtime_error("wait for a fence that does not exist");
    while (d.reached < fence) {
        d.submitted.wait(l, [&] { return d.points.front().known || !d.error.empty(); });
        if (!d.error.empty()) throw std::runtime_error(d.error);
        const Impl::Point p = d.points.front();    // only this thread removes points
        l.unlock();
        must(d.dev.wait(p.ticket), "waiting for the GPU");
        l.lock();
        d.pass(p);
        d.points.pop_front();
    }
}

std::uint64_t ExpertGpu::address(const cache::Slot& slot) const {
    const Impl::Class& c = impl_->classes.at(slot.size_class);
    if (slot.tier != cache::Tier::Vram) throw std::invalid_argument("not a VRAM slot");
    return c.buffers.at(slot.index / c.per_buffer).address() + slot.index % c.per_buffer * c.stride;
}

std::uint64_t ExpertGpu::vram_bytes() const { return impl_->bytes; }
const vk::Buffer& ExpertGpu::buffer_of(std::uint64_t address) const {
    for (const auto& c : impl_->classes)
        for (const auto& b : c.buffers)
            if (address >= b.address() && address < b.address() + b.size()) return b;
    throw std::invalid_argument("address outside the expert slots");
}
vk::Ticket ExpertGpu::visible() const { return impl_->visible; }

}  // namespace eng::memio
