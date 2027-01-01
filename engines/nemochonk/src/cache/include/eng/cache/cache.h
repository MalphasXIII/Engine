#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace eng::cache {

struct ExpertId {
    std::uint16_t layer = 0;
    std::uint16_t expert = 0;
    friend bool operator==(const ExpertId&, const ExpertId&) = default;
};

enum class Tier : std::uint8_t { Disk = 0, Ram = 1, Vram = 2 };
enum class Policy : std::uint8_t { Lru, Lfu, Adaptive, Predictive };
enum class Mode : std::uint8_t { Exact, Approximate };

// A physical place, managed by the caller. index is below slot_count(tier, size_class).
struct Slot {
    Tier tier = Tier::Disk;          // Ram or Vram once valid
    std::uint16_t size_class = 0;
    std::uint32_t index = 0;
    friend bool operator==(const Slot&, const Slot&) = default;
};

struct Config {
    std::uint16_t layers = 40;
    std::uint16_t experts = 384;                  // per layer
    std::uint16_t max_open_tickets = 2;           // begin() calls not yet ended
    std::vector<std::uint32_t> expert_bytes;      // one entry per layer
    std::uint64_t vram_bytes = 0;                 // may be 0
    std::uint64_t ram_bytes = 0;
    Policy policy = Policy::Adaptive;
    Mode mode = Mode::Exact;
    double half_life_passes = 5120;               // decay of the frequency estimate, in begin() calls: 128 tokens
                                                  // of 40 layers. 512 re-read the SSD constantly (257 MB per token, 40 now)
    float max_skipped_weight = 0.35f;             // Approximate: per position, share of the weight sum
    float max_ram_skipped = 0;                    // Approximate: the same share, for experts present in RAM only
    std::uint8_t min_experts_per_position = 3;    // Approximate: never compute fewer
};

// One selected expert of one position. weight >= 0, as produced by the router.
struct Selection {
    std::uint16_t expert = 0;
    std::uint8_t position = 0;                    // 0..7
    float weight = 0;
};

enum class Action : std::uint8_t {
    Gpu,        // resident in VRAM: compute there
    Cpu,        // resident in RAM: compute there
    LoadCpu,    // a transfer Disk -> RAM must finish first, then compute from RAM
    Skip,       // Approximate only: no position computes this expert
};

struct Item {
    std::uint16_t expert = 0;
    Action action = Action::Skip;
    std::uint8_t compute_mask = 0;                // bit p: position p computes this expert
    std::uint8_t skip_mask = 0;                   // bit p: position p selected it but skips it
    Slot slot;                                    // valid unless action == Skip
    std::uint64_t transfer = 0;                   // id of the transfer to wait for, 0 if none
};

struct Transfer {
    std::uint64_t id = 0;                         // never 0
    ExpertId expert;
    Tier from = Tier::Disk;                       // Disk, or Ram for a promotion
    std::optional<Slot> source;                   // set when from == Ram
    Slot destination;
    std::uint32_t bytes = 0;
};

struct Plan {
    std::uint64_t ticket = 0;
    std::vector<Item> items;                      // one per distinct expert: Gpu, then Cpu, LoadCpu, Skip
    std::vector<Transfer> transfers;              // demand loads to start now, most useful first
};

struct Stats {
    std::uint64_t passes = 0;                     // calls of begin()
    std::uint64_t selections = 0;                 // (position, expert) pairs
    std::uint64_t vram_hits = 0, ram_hits = 0;    // pairs
    std::uint64_t misses = 0;                     // pairs that waited for the disk
    std::uint64_t skipped = 0;                    // pairs
    double selected_weight = 0, skipped_weight = 0;
    std::uint64_t demand_bytes = 0, prefetch_bytes = 0, promoted_bytes = 0;
    std::uint64_t evictions_vram = 0, evictions_ram = 0;
    std::uint64_t failed_transfers = 0;
};

// How often the router asked for one expert, and where it was. In (position, expert) pairs, never reset.
struct Census {
    std::uint64_t vram = 0, ram = 0, disk = 0, skipped = 0;
};

class Cache {
public:
    explicit Cache(const Config& config);         // throws std::invalid_argument
    ~Cache();
    Cache(Cache&&) noexcept;
    Cache& operator=(Cache&&) noexcept;

    std::uint16_t size_class(std::uint16_t layer) const;
    std::uint16_t size_class_count() const;
    std::uint32_t slot_bytes(std::uint16_t size_class) const;
    std::uint32_t slot_count(Tier tier, std::uint16_t size_class) const;

    // Initial fill, best experts first: transfers Disk -> Vram and Disk -> Ram.
    void warm_up(std::vector<Transfer>& out);

    // The router chose these experts for one layer. `plan` is reused between calls.
    void begin(std::uint16_t layer, std::span<const Selection> selections, Plan& plan);

    // The transfer finished (or failed). A failed one frees its destination.
    void finish_transfer(std::uint64_t id, bool ok);

    // The layer has been computed: its slots may be evicted again.
    void end(std::uint64_t ticket);

    // Idle work within a byte budget: promotions Ram -> Vram and prefetches Disk -> Ram.
    // `next_layer` is the layer that will run next.
    void background(std::uint16_t next_layer, std::uint64_t max_bytes, std::vector<Transfer>& out);

    std::optional<Slot> where(ExpertId id) const; // best tier; empty when on disk or still loading
    void set_mode(Mode mode, float max_skipped_weight);
    void set_ram_skip(float max_ram_skipped);
    Stats stats() const;
    const std::vector<Census>& census() const;    // [layer * experts + expert]
    void reset_stats();

    // Learned usage, to start well next time. load returns false and changes nothing on bad data.
    std::vector<std::uint8_t> save_usage() const;
    bool load_usage(std::span<const std::uint8_t> data);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace eng::cache
