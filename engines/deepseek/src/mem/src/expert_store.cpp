#include "eng/mem/expert_store.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#endif

namespace eng::mem {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Measure {
    double& destination;
    Clock::time_point start = Clock::now();
    double exclude = 0;
    ~Measure() { destination += std::max(0., elapsed(start) - exclude); }
};
constexpr std::size_t page_size = 4096;
std::size_t align_up(std::size_t number, std::size_t multiple) {
    if (number > std::numeric_limits<std::size_t>::max() - (multiple - 1))
        throw std::length_error("slot alignment overflow");
    return (number + multiple - 1) & ~(multiple - 1);
}
struct Allocation {
    std::byte* ptr = nullptr;
    Allocation() = default;
    explicit Allocation(std::size_t bytes) {
        if (!bytes) return;
#ifdef _WIN32
        ptr = static_cast<std::byte*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
        ptr = static_cast<std::byte*>(::operator new(bytes, std::align_val_t(page_size), std::nothrow));
#endif
        if (!ptr) {
            struct AllocationError : std::bad_alloc {
                std::string message;
                explicit AllocationError(std::size_t n) : message("could not reserve " + std::to_string(n) + " RAM bytes") {}
                const char* what() const noexcept override { return message.c_str(); }
            };
            throw AllocationError(bytes);
        }
    }
    Allocation(Allocation&& other) noexcept : ptr(std::exchange(other.ptr, nullptr)) {}
    Allocation& operator=(Allocation&& other) noexcept {
        if (this != &other) {
            Allocation old(std::move(*this));
            ptr = std::exchange(other.ptr, nullptr);
        }
        return *this;
    }
    ~Allocation() {
        if (ptr) {
#ifdef _WIN32
            VirtualFree(ptr, 0, MEM_RELEASE);
#else
            ::operator delete(ptr, std::align_val_t(page_size));
#endif
        }
    }
};
bool valid(const Layout& l, std::uint32_t capacity) {
    const std::pair<std::uint32_t, std::uint32_t> parts[] = {{l.gate, l.gate_bytes}, {l.up, l.up_bytes}, {l.down, l.down_bytes}};
    for (std::size_t a = 0; a < 3; ++a) {
        const auto [start, size] = parts[a];
        if (start % 4 || size == 0 || start > capacity || size > capacity - start) return false;
        for (std::size_t b = 0; b < a; ++b) {
            const auto [other, length] = parts[b];
            if (start < other + length && other < start + size) return false;
        }
    }
    return true;
}
Layout packed(const Layout& l, std::size_t capacity) {
    const auto up = align_up(l.gate_bytes, 256);
    const auto down = align_up(up + l.up_bytes, 256);
    if (down > capacity || l.down_bytes > capacity - down || down > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("packed matrices exceed VRAM slot");
    return {0, static_cast<std::uint32_t>(up), static_cast<std::uint32_t>(down), l.gate_bytes, l.up_bytes, l.down_bytes};
}
}
struct ExpertStore::Impl {
    struct Slots {
        Allocation storage;
        std::size_t stride = 0, gpu_stride = 0;
        std::vector<Layout> ram, vram;
        std::vector<std::uint32_t> generation = std::vector<std::uint32_t>(ram.size());   // reads started, per RAM slot
    };
    struct Flight {
        cache::Transfer transfer;
        Urgency urgency;
        std::uint32_t retries = 0;
        Fence fence = 0;
    };
    struct Ticket { std::uint64_t id; Fence last_use; };
    Config cfg;
    Disk& disk;
    Gpu& gpu;
    cache::Cache cache;
    std::vector<Slots> classes;
    std::vector<Flight> flights;
    std::vector<Ticket> tickets;
    std::vector<cache::Transfer> idle;
    std::vector<Skipped> skipped;
    cache::Plan plan;
    Timing timing;
    std::array<bool, 48> seen{}, failed{};
    std::uint64_t reserved = 0;
    std::size_t remaining = 0;
    bool open = false;

    Impl(const Config& config, Disk& storage, Gpu& device)
        : cfg(config), disk(storage), gpu(device), cache(config.cache) {
        if (config.warm_up_buffers > 1024 || config.read_retries > 100)
            throw std::invalid_argument("invalid store configuration");
        std::size_t total_slots = 0;
        classes.reserve(cache.size_class_count());
        for (std::uint16_t i = 0; i < cache.size_class_count(); ++i) {
            const auto capacity = cache.slot_bytes(i);
            const auto ram = cache.slot_count(cache::Tier::Ram, i);
            const auto vram = cache.slot_count(cache::Tier::Vram, i);
            const auto stride = align_up(capacity, page_size);
            if (ram && stride > std::numeric_limits<std::size_t>::max() / ram) throw std::bad_alloc();
            const auto size = stride * ram;
            classes.push_back({Allocation(size), stride, align_up(capacity, 256),
                               std::vector<Layout>(ram), std::vector<Layout>(vram)});
            reserved += size;
            total_slots += static_cast<std::size_t>(ram) + vram;
        }
        flights.reserve(total_slots);
        idle.reserve(total_slots);
        tickets.reserve(cfg.cache.max_open_tickets);
        skipped.reserve(48);
        plan.items.reserve(48);
        plan.transfers.reserve(48);
    }
    const Slots& slots(cache::Slot slot) const { return classes.at(slot.size_class); }
    std::byte* address(cache::Slot slot) const {
        const auto& cls = slots(slot);
        if (slot.tier != cache::Tier::Ram || slot.index >= cls.ram.size()) throw std::invalid_argument("invalid RAM slot");
        return cls.storage.ptr + cls.stride * slot.index;
    }
    Layout& layout(cache::Slot slot) {
        auto& cls = classes.at(slot.size_class);
        return (slot.tier == cache::Tier::Ram ? cls.ram : cls.vram).at(slot.index);
    }
    auto lookup(std::uint64_t id) {
        return std::find_if(flights.begin(), flights.end(), [id](const Flight& f) { return f.transfer.id == id; });
    }
    void completed(std::size_t index, bool ok) {
        const auto t = flights[index].transfer;
        cache.finish_transfer(t.id, ok);
        if (!ok) {
            ++timing.failed;
            for (std::size_t i = 0; i < plan.items.size() && open; ++i)
                if (plan.items[i].transfer == t.id) failed[i] = true;
        }
        flights[index] = flights.back();
        flights.pop_back();
    }
    void read(const Flight& flight) {
        const auto& t = flight.transfer;
        if (flight.urgency == Urgency::Demand) ++timing.demand_reads;
        else ++timing.prefetch_reads;
        ++classes[t.destination.size_class].generation[t.destination.index];
        disk.read(t.id, t.expert, address(t.destination), t.bytes, flight.urgency);
    }
    void launch_read(const cache::Transfer& t, Urgency urgency) {
        flights.push_back({t, urgency});
        try { read(flights.back()); }
        catch (...) { completed(flights.size() - 1, false); }
    }
    void disk_complete(const Completion& completion) {
        auto it = lookup(completion.id);
        if (it == flights.end() || it->transfer.source) return;
        const auto index = static_cast<std::size_t>(it - flights.begin());
        const auto slot = it->transfer.destination;
        if (completion.ok && valid(completion.layout, it->transfer.bytes)) {
            layout(slot) = completion.layout;
            completed(index, true);
            return;
        }
        if (it->urgency == Urgency::Demand && it->retries < cfg.read_retries && open) {
            ++it->retries;
            ++timing.retries;
            try { read(*it); return; } catch (...) {}
        }
        completed(index, false);
    }
    bool poll_disk(std::uint32_t timeout) {
        Completion done;
        if (!disk.next(done, timeout)) return false;
        disk_complete(done);
        return true;
    }
    void progress_gpu(Fence fence) {
        for (std::size_t i = 0; i < flights.size();) {
            const auto& f = flights[i];
            if (f.transfer.source && f.fence && f.fence <= fence) completed(i, true);
            else ++i;
        }
        auto first = tickets.begin();
        while (first != tickets.end() && first->last_use <= fence) {
            cache.end(first->id);
            ++first;
        }
        tickets.erase(tickets.begin(), first);
    }
    void poll() {
        progress_gpu(gpu.completed());
        while (poll_disk(0)) {}
    }
    std::size_t ready_index() const {
        for (std::size_t i = 0; i < plan.items.size(); ++i) {
            const auto& item = plan.items[i];
            if (seen[i] || !item.compute_mask || failed[i]) continue;
            if (item.transfer && std::any_of(flights.begin(), flights.end(),
                [&](const auto& flight) { return flight.transfer.id == item.transfer; })) continue;
            return i;
        }
        return plan.items.size();
    }
    void close(Fence last_use) {
        if (!open) throw std::logic_error("no open layer");
        if (!last_use) cache.end(plan.ticket);
        else tickets.push_back({plan.ticket, last_use});
        open = false;
    }
    void drain() noexcept {
        if (open) { try { close(0); } catch (...) {} }
        for (const auto& f : flights)
            if (!f.transfer.source) { try { disk.cancel(f.transfer.id); } catch (...) {} }
        while (std::any_of(flights.begin(), flights.end(), [](const auto& f) { return !f.transfer.source; })) {
            try { static_cast<void>(poll_disk(100)); } catch (...) {}
        }
        Fence last = 0;
        for (const auto& ticket : tickets) last = std::max(last, ticket.last_use);
        for (const auto& f : flights) last = std::max(last, f.fence);
        try {
            if (last) gpu.wait(last);
            progress_gpu(last);
        } catch (...) {}
        while (!flights.empty()) {
            try { completed(flights.size() - 1, false); } catch (...) { flights.pop_back(); }
        }
        for (const auto& ticket : tickets) {
            try { cache.end(ticket.id); } catch (...) {}
        }
    }
};
ExpertStore::ExpertStore(const Config& config, Disk& disk, Gpu& gpu) : impl_(std::make_unique<Impl>(config, disk, gpu)) {}
ExpertStore::~ExpertStore() { impl_->drain(); }

void ExpertStore::warm_up(const std::function<bool(std::uint64_t, std::uint64_t)>& progress) {
    auto& p = *impl_;
    if (p.open) throw std::logic_error("cannot warm up an open layer");
    p.poll();
    while (!p.flights.empty() || !p.tickets.empty()) {
        Fence next = p.tickets.empty() ? 0 : p.tickets.front().last_use;
        for (const auto& f : p.flights) if (f.fence) next = next ? std::min(next, f.fence) : f.fence;
        if (next) p.gpu.wait(next); else static_cast<void>(p.poll_disk(100));
        p.poll();
    }
    p.cache.warm_up(p.idle);
    std::uint64_t total = 0, done = 0;
    std::size_t temporary_bytes = 0;
    for (const auto& t : p.idle) {
        total += t.bytes;
        if (t.destination.tier == cache::Tier::Vram)
            temporary_bytes = std::max(temporary_bytes, static_cast<std::size_t>(t.bytes));
    }
    std::size_t i = 0;
    try {
        Allocation staging(p.cfg.warm_up_buffers ? temporary_bytes : 0);
        bool continuing = !progress || progress(0, total);
        for (; i < p.idle.size(); ++i) {
            const auto& t = p.idle[i];
            const bool vram = t.destination.tier == cache::Tier::Vram;
            bool ok = false;
            if (continuing && (!vram || staging.ptr)) {
                auto* address = vram ? staging.ptr : p.address(t.destination);
                ++p.timing.prefetch_reads;
                try {
                    p.disk.read(t.id, t.expert, address, t.bytes, Urgency::Background);
                } catch (...) {
                    p.cache.finish_transfer(t.id, false);
                    ++p.timing.failed;
                    continue;
                }
                Completion completion;
                while (!p.disk.next(completion, 100) || completion.id != t.id) {}
                if (completion.ok && valid(completion.layout, t.bytes)) {
                    if (vram) {
                        const auto layout = packed(completion.layout, p.slots(t.destination).gpu_stride);
                        p.gpu.copy(t.destination, address, completion.layout, layout);
                        const auto fence = p.gpu.flush();
                        if (!fence) throw std::runtime_error("GPU copy returned no fence");
                        p.gpu.wait(fence);
                        p.layout(t.destination) = layout;
                    } else p.layout(t.destination) = completion.layout;
                    ok = true;
                    done += t.bytes;
                }
            }
            p.cache.finish_transfer(t.id, ok);
            if (continuing && progress) {
                try { continuing = progress(done, total); }
                catch (...) { ++i; throw; }
            }
        }
    } catch (...) {
        for (; i < p.idle.size(); ++i) p.cache.finish_transfer(p.idle[i].id, false);
        throw;
    }
}

void ExpertStore::begin(std::uint16_t layer, std::span<const cache::Selection> selections) {
    auto& p = *impl_;
    if (p.open) throw std::logic_error("previous layer is still open");
    Measure measure{p.timing.bookkeeping_ms};
    p.poll();
    if (p.tickets.size() == p.cfg.cache.max_open_tickets) {
        const auto start = Clock::now();
        p.gpu.wait(p.tickets.front().last_use);
        measure.exclude += elapsed(start);
        p.timing.ticket_wait_ms += measure.exclude;
        p.poll();
    }
    p.cache.begin(layer, selections, p.plan);
    p.open = true;
    ++p.timing.layers;
    p.seen.fill(false);
    p.failed.fill(false);
    p.remaining = 0;
    p.skipped.clear();
    try {
        for (const auto& item : p.plan.items) {
            if (item.skip_mask) p.skipped.push_back({item.expert, item.skip_mask});
            if (item.compute_mask) ++p.remaining;
        }
        for (const auto& t : p.plan.transfers) p.launch_read(t, Urgency::Demand);
        for (const auto& item : p.plan.items) {
            if (item.action != cache::Action::LoadCpu || !item.transfer) continue;
            const auto it = p.lookup(item.transfer);
            if (it != p.flights.end() && it->urgency != Urgency::Demand) {
                p.disk.set_urgency(item.transfer, Urgency::Demand);
                it->urgency = Urgency::Demand;
            }
        }
    } catch (...) { p.close(0); throw; }
}
bool ExpertStore::next(Ready& out) {
    auto& p = *impl_;
    if (!p.open) throw std::logic_error("no open layer");
    Measure measure{p.timing.bookkeeping_ms};
    while (p.remaining) {
        p.poll();
        const auto index = p.ready_index();
        if (index != p.plan.items.size()) {
            const auto& item = p.plan.items[index];
            p.seen[index] = true;
            --p.remaining;
            const bool on_gpu = item.action == cache::Action::Gpu;
            out = {item.expert, item.compute_mask, on_gpu, item.slot, on_gpu ? nullptr : p.address(item.slot),
                p.layout(item.slot)};
            return true;
        }
        if (std::any_of(p.failed.begin(), p.failed.end(), [](bool bad) { return bad; }))
            throw std::runtime_error("demand expert read failed");
        const auto start = Clock::now();
        static_cast<void>(p.poll_disk(100));
        const auto blocked = elapsed(start);
        p.timing.demand_wait_ms += blocked;
        measure.exclude += blocked;
    }
    return false;
}
bool ExpertStore::next_would_block() {
    auto& p = *impl_;
    if (!p.open) throw std::logic_error("no open layer");
    p.poll();
    return p.remaining && p.ready_index() == p.plan.items.size() &&
           std::none_of(p.failed.begin(), p.failed.end(), [](bool bad) { return bad; });
}
std::span<const Skipped> ExpertStore::skipped() const {
    if (!impl_->open) throw std::logic_error("no open layer");
    return impl_->skipped;
}
void ExpertStore::tiers(std::uint16_t layer, std::span<cache::Tier> out) const {
    if (layer >= impl_->cfg.cache.layers || out.size() != impl_->cfg.cache.experts) throw std::invalid_argument("tiers: bad layer or size");
    for (std::size_t e = 0; e < out.size(); ++e) {
        const auto slot = impl_->cache.where({layer, static_cast<std::uint16_t>(e)});
        out[e] = slot ? slot->tier : cache::Tier::Disk;
    }
}
void ExpertStore::end(Fence last_use) {
    auto& p = *impl_;
    if (!p.open || p.remaining) throw std::logic_error("layer is not fully consumed");
    Measure measure{p.timing.bookkeeping_ms};
    p.close(last_use);
}
void ExpertStore::abort(Fence last_use) {
    auto& p = *impl_;
    if (!p.open) throw std::logic_error("no open layer");
    for (auto& f : p.flights) {
        if (!f.transfer.source && f.urgency == Urgency::Demand) {
            f.urgency = Urgency::Background;
            p.disk.cancel(f.transfer.id);
        }
    }
    p.close(last_use);
}
void ExpertStore::background(std::uint16_t next_layer) {
    auto& p = *impl_;
    if (p.open) throw std::logic_error("background must run between layers");
    Measure measure{p.timing.bookkeeping_ms};
    p.poll();
    const auto pending = static_cast<std::size_t>(std::count_if(p.flights.begin(), p.flights.end(), [](const auto& f) {
        return !f.transfer.source;
    }));
    const auto free = pending < p.cfg.max_prefetch_reads ? p.cfg.max_prefetch_reads - pending : 0;
    const auto size = p.cache.slot_bytes(p.cache.size_class(next_layer));
    p.cache.background(next_layer, std::min(p.cfg.background_bytes_per_layer, free * static_cast<std::uint64_t>(size)), p.idle);
    const auto first = p.flights.size();
    for (const auto& t : p.idle) {
        if (!t.source) { p.launch_read(t, Urgency::Prefetch); continue; }
        try {
            const auto& source = p.layout(*t.source);
            const auto layout = packed(source, p.slots(t.destination).gpu_stride);
            p.gpu.copy(t.destination, p.address(*t.source), source, layout);
            p.layout(t.destination) = layout;
            p.flights.push_back({t, Urgency::Background});
            ++p.timing.promotions;
        } catch (...) {
            p.cache.finish_transfer(t.id, false);
            ++p.timing.failed;
        }
    }
    const bool copies = std::any_of(p.flights.begin() + static_cast<std::ptrdiff_t>(first), p.flights.end(),
        [](const auto& f) { return f.transfer.source.has_value(); });
    if (!copies) return;
    try {
        const auto fence = p.gpu.flush();
        if (!fence) throw std::runtime_error("GPU copy returned no fence");
        for (std::size_t i = first; i < p.flights.size(); ++i)
            if (p.flights[i].transfer.source) p.flights[i].fence = fence;
    } catch (...) {
        for (std::size_t i = first; i < p.flights.size();)
            if (p.flights[i].transfer.source) p.completed(i, false); else ++i;
        throw;
    }
}
void ExpertStore::set_mode(cache::Mode mode, float skipped) { impl_->cache.set_mode(mode, skipped); }
void ExpertStore::set_ram_skip(float share) { impl_->cache.set_ram_skip(share); }
std::uint64_t ExpertStore::vram_offset(const cache::Slot& slot) const {
    const auto& cls = impl_->slots(slot);
    if (slot.tier != cache::Tier::Vram || slot.index >= cls.vram.size()) throw std::invalid_argument("invalid VRAM slot");
    return static_cast<std::uint64_t>(slot.index) * cls.gpu_stride;
}
std::uint64_t ExpertStore::ram_reserved_bytes() const { return impl_->reserved; }
bool ExpertStore::in_ram(std::uint16_t layer, std::uint16_t expert, InRam& out) const {
    const auto slot = impl_->cache.where({layer, expert});
    if (!slot || slot->tier != cache::Tier::Ram) return false;
    const auto& c = impl_->slots(*slot);
    out = {impl_->address(*slot), c.ram[slot->index], c.generation[slot->index]};
    return true;
}
std::vector<ExpertStore::RamBlock> ExpertStore::ram_blocks() const {
    std::vector<RamBlock> out;
    for (const auto& c : impl_->classes)
        if (!c.ram.empty()) out.push_back({c.storage.ptr, static_cast<std::uint64_t>(c.stride) * c.ram.size(), c.stride});
    return out;
}
cache::Stats ExpertStore::cache_stats() const { return impl_->cache.stats(); }
const std::vector<cache::Census>& ExpertStore::census() const { return impl_->cache.census(); }
Timing ExpertStore::timing() const { return impl_->timing; }
void ExpertStore::reset_stats() { impl_->timing = {}; impl_->cache.reset_stats(); }
std::vector<std::uint8_t> ExpertStore::save_usage() const { return impl_->cache.save_usage(); }
bool ExpertStore::load_usage(std::span<const std::uint8_t> data) { return impl_->cache.load_usage(data); }
}
