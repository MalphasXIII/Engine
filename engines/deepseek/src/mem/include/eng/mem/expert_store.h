#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "eng/cache/cache.h"

namespace eng::mem {

// Where the three matrices of an expert start inside its slot.
struct Layout {
    std::uint32_t gate = 0, up = 0, down = 0;                 // byte offsets, multiples of 4
    std::uint32_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
};

struct Completion {
    std::uint64_t id = 0;
    bool ok = false;
    Layout layout;               // Disk only, when ok
    std::string error;           // when not ok
};

enum class Urgency : std::uint8_t { Demand = 0, Prefetch = 1, Background = 2 };

// Asynchronous reads. Called by one thread, except wake().
class Disk {
public:
    virtual ~Disk() = default;
    // Reads one expert into `slot` (4096-aligned, `capacity` bytes), which must stay valid until the
    // completion is returned. The layout is chosen by the implementation.
    virtual void read(std::uint64_t id, cache::ExpertId expert, std::byte* slot, std::size_t capacity, Urgency urgency) = 0;
    virtual void set_urgency(std::uint64_t id, Urgency urgency) = 0;      // unknown or finished id: ignored
    virtual void cancel(std::uint64_t id) = 0;                             // it still completes, possibly with ok
    // Waits up to timeout_ms (0 = poll) for one completion. False: nothing yet, or woken.
    virtual bool next(Completion& out, std::uint32_t timeout_ms) = 0;
    virtual void wake() = 0;                                               // any thread: ends a waiting next()
};

using Fence = std::uint64_t;     // grows with each GPU submission; 0 = nothing to wait for

// Copies to VRAM and progress of the GPU. Called by one thread.
class Gpu {
public:
    virtual ~Gpu() = default;
    // Starts copying the three matrices to consecutive places of the VRAM slot, each at the same 4-byte
    // alignment rules as Layout. `source` stays valid until the returned fence is reached.
    // Copies issued before the next flush() may be grouped.
    virtual void copy(const cache::Slot& destination, const std::byte* source, const Layout& from, const Layout& to) = 0;
    virtual Fence flush() = 0;                                             // submits the copies issued so far
    virtual Fence completed() = 0;                                         // every fence up to this one is reached
    virtual void wait(Fence fence) = 0;                                    // throws std::runtime_error if the device is lost
};

struct Config {
    cache::Config cache;                       // expert_bytes = slot capacity per layer, padding included
    std::uint32_t warm_up_buffers = 8;         // RAM buffers for direct disk to VRAM loads, freed after warm-up
    std::uint32_t max_prefetch_reads = 8;      // at most this many low-priority reads at once
    std::uint64_t background_bytes_per_layer = std::uint64_t{32} << 20;
    std::uint32_t read_retries = 2;            // for a failed demand read
};

// One expert to compute now.
struct Ready {
    std::uint16_t expert = 0;
    std::uint8_t compute_mask = 0;             // bit p: position p uses it
    bool on_gpu = false;
    cache::Slot slot;                          // Vram slot when on_gpu
    const std::byte* data = nullptr;           // RAM address of the slot otherwise
    Layout layout;                             // inside the slot
};

struct Skipped {
    std::uint16_t expert = 0;
    std::uint8_t skip_mask = 0;
};

struct Timing {                                // since the last reset
    std::uint64_t layers = 0;
    double demand_wait_ms = 0;                 // time next() really blocked on the disk
    double ticket_wait_ms = 0;                 // time begin() blocked on the GPU
    double bookkeeping_ms = 0;                 // everything else in begin, next, end and background
    std::uint64_t demand_reads = 0, prefetch_reads = 0, promotions = 0, retries = 0, failed = 0;
};

class ExpertStore {
public:
    // `disk` and `gpu` must outlive the store. Throws std::invalid_argument or std::bad_alloc.
    ExpertStore(const Config& config, Disk& disk, Gpu& gpu);
    ~ExpertStore();                            // waits until no buffer is in use
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // Initial fill, blocking. progress(done, total) in bytes; returning false stops the fill cleanly.
    void warm_up(const std::function<bool(std::uint64_t, std::uint64_t)>& progress = {});

    // One layer: begin, then next() until it returns false, then end().
    void begin(std::uint16_t layer, std::span<const cache::Selection> selections);
    // Experts by the order in which they can be computed: GPU, then RAM, then disk as reads finish.
    // Blocks only when everything left is still being read. Throws std::runtime_error when a demand
    // read failed for good: the layer must then be closed with abort().
    bool next(Ready& out);
    bool next_would_block();                   // true: do other work first
    std::span<const Skipped> skipped() const;  // valid until end()
    // Best tier of every expert of a layer; an expert still being loaded counts as Disk.
    // out has one entry per expert. Never blocks. Any time outside another call.
    void tiers(std::uint16_t layer, std::span<cache::Tier> out) const;
    // `last_use`: fence after which the GPU no longer reads the slots of this layer.
    void end(Fence last_use);
    void abort(Fence last_use);

    // Between layers: handles finished work, starts promotions and prefetches. Never blocks.
    void background(std::uint16_t next_layer);

    void set_mode(cache::Mode mode, float max_skipped_weight);
    // Bytes of VRAM slot `slot`, from the start of the memory of its size class.
    std::uint64_t vram_offset(const cache::Slot& slot) const;
    std::uint64_t ram_reserved_bytes() const;
    // The RAM slots, one block per size class, for a device that reads them in place. Fixed for life.
    struct RamBlock { std::byte* data = nullptr; std::uint64_t bytes = 0, slot_bytes = 0; };
    std::vector<RamBlock> ram_blocks() const;
    // An expert whose best place is RAM, ready to be read. The same address with the same generation still
    // holds the same bytes. False when it is elsewhere or still loading.
    struct InRam { const std::byte* data = nullptr; Layout layout; std::uint32_t generation = 0; };
    bool in_ram(std::uint16_t layer, std::uint16_t expert, InRam& out) const;
    void set_ram_skip(float max_ram_skipped);     // see cache::Config
    cache::Stats cache_stats() const;
    const std::vector<cache::Census>& census() const;
    Timing timing() const;
    void reset_stats();
    std::vector<std::uint8_t> save_usage() const;
    bool load_usage(std::span<const std::uint8_t> data);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eng::mem
