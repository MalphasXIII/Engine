#include "eng/cache/cache.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace eng::cache {
namespace {
constexpr auto none = std::numeric_limits<std::uint32_t>::max();
int level(Tier tier) { return tier == Tier::Vram ? 1 : 0; }
}
struct Cache::Impl {
    struct Entry {
        std::array<std::uint32_t, 2> slot{none, none};
        std::array<bool, 2> ready{};
        std::uint64_t last = 0;
        double frequency = 0, weight = 0, rank = 0;
    };
    struct Cell {
        std::uint32_t owner = none;
        unsigned pins = 0;
        bool background = false;
        Transfer transfer{};
    };
    struct Heap {
        std::vector<std::uint32_t> slots;
        std::vector<std::uint32_t> positions;
    };
    struct Bin {
        std::uint32_t bytes = 0, population = 0;
        std::uint32_t held = 0;  // RAM cells that background transfers write or read
        std::array<std::vector<Cell>, 2> cells;
        std::array<Heap, 2> heaps;
    };
    struct Ticket {
        std::uint64_t id = 0;
        std::uint16_t size_class = 0;
        std::array<Slot, 48> slots{};
        unsigned count = 0;
    };
    struct Edge { std::uint64_t key = 0; std::uint32_t count = 0; };
    Config cfg;
    Stats totals;
    std::uint64_t clock = 0, serial = 0;
    std::vector<std::uint16_t> classes;
    std::vector<Entry> entries;
    std::vector<Census> census;
    std::vector<Bin> bins;
    std::vector<Ticket> tickets;
    std::vector<std::pair<std::uint64_t, Slot>> pending;
    std::vector<Edge> edges;
    std::vector<std::pair<double, std::uint32_t>> ranked;   // background(), kept to avoid allocating
    std::array<std::uint32_t, 48> previous{};
    unsigned previous_count = 0;
    std::uint16_t previous_layer = 0;

    std::uint32_t index(ExpertId id) const {
        if (id.layer >= cfg.layers || id.expert >= cfg.experts)
            throw std::invalid_argument("expert id out of range");
        return static_cast<std::uint32_t>(id.layer) * cfg.experts + id.expert;
    }
    ExpertId id(std::uint32_t i) const {
        return {static_cast<std::uint16_t>(i / cfg.experts), static_cast<std::uint16_t>(i % cfg.experts)};
    }
    std::uint16_t cls(std::uint32_t i) const { return classes[i / cfg.experts]; }
    Cell& cell(Slot slot) { return bins[slot.size_class].cells[level(slot.tier)][slot.index]; }
    double decay(std::uint64_t elapsed) const { return std::exp2(-static_cast<double>(elapsed) / cfg.half_life_passes); }
    double rank(std::uint32_t i, const Entry& e) const {
        if (cfg.policy == Policy::Lru) return static_cast<double>(e.last);
        const auto age_term = static_cast<double>(e.last) / cfg.half_life_passes;
        if (cfg.policy == Policy::Lfu)
            return e.frequency ? std::log2(e.frequency) + age_term : -std::numeric_limits<double>::infinity();
        return std::log2((e.frequency + e.weight + 1) *
            (1 + static_cast<double>(cfg.expert_bytes[id(i).layer]) / 1048576)) + age_term;
    }
    double score(std::uint32_t i) const {
        const auto& e = entries[i];
        if (cfg.policy == Policy::Lru) return static_cast<double>(e.last);
        const auto d = decay(clock - e.last);
        if (cfg.policy == Policy::Lfu) return e.frequency * d;
        return (e.frequency + e.weight + 1) * d *
            (1 + static_cast<double>(cfg.expert_bytes[id(i).layer]) / 1048576);
    }
    Edge& edge(std::uint32_t a, std::uint32_t b) {
        const auto key = ((static_cast<std::uint64_t>(a) << 32) | b) + 1;
        return edges[(key * 11400714819323198485ULL >> 44) & (edges.size() - 1)];
    }
    double prediction(std::uint32_t i) {
        if (edges.empty() || (previous_layer + 1) % cfg.layers != id(i).layer) return 0;
        double sum = 0;
        for (unsigned j = 0; j < previous_count; ++j) {
            const auto a = previous[j];
            const auto& entry = edge(a, i);
            if (entry.key == ((static_cast<std::uint64_t>(a) << 32) | i) + 1)
                sum += std::log1p(entry.count);
        }
        return sum;
    }
    double key(const Bin& bin, int l, std::uint32_t i) const {
        const auto owner = bin.cells[l][i].owner;
        if (owner == none) return -std::numeric_limits<double>::infinity();
        return std::max(-std::numeric_limits<double>::max(), entries[owner].rank);
    }
    bool earlier(const Bin& bin, int l, std::uint32_t a, std::uint32_t b) const {
        const auto x = key(bin, l, a), y = key(bin, l, b);
        return x == y ? a < b : x < y;
    }
    static void swap_slots(Heap& heap, std::uint32_t a, std::uint32_t b) {
        std::swap(heap.slots[a], heap.slots[b]);
        heap.positions[heap.slots[a]] = a;
        heap.positions[heap.slots[b]] = b;
    }
    void repair(Bin& bin, int l, std::uint32_t index) {
        auto& heap = bin.heaps[l];
        while (index) {
            const auto parent = (index - 1) / 2;
            if (!earlier(bin, l, heap.slots[index], heap.slots[parent])) break;
            swap_slots(heap, index, parent);
            index = parent;
        }
        while (static_cast<std::size_t>(index) * 2 + 1 < heap.slots.size()) {
            auto child = index * 2 + 1;
            if (static_cast<std::size_t>(child) + 1 < heap.slots.size() &&
                earlier(bin, l, heap.slots[child + 1], heap.slots[child])) ++child;
            if (!earlier(bin, l, heap.slots[child], heap.slots[index])) break;
            swap_slots(heap, index, child);
            index = child;
        }
    }
    void insert(Slot slot) {
        auto& bin = bins[slot.size_class];
        const auto l = level(slot.tier);
        auto& heap = bin.heaps[l];
        if (heap.positions[slot.index] != none) return;
        const auto pos = static_cast<std::uint32_t>(heap.slots.size());
        heap.positions[slot.index] = pos;
        heap.slots.push_back(slot.index);
        repair(bin, l, pos);
    }
    void remove(Slot slot) {
        auto& bin = bins[slot.size_class];
        const auto l = level(slot.tier);
        auto& heap = bin.heaps[l];
        const auto pos = heap.positions[slot.index];
        if (pos == none) return;
        const auto last = static_cast<std::uint32_t>(heap.slots.size() - 1);
        swap_slots(heap, pos, last);
        heap.slots.pop_back();
        heap.positions[slot.index] = none;
        if (pos != last) repair(bin, l, pos);
    }
    std::uint32_t victim(std::uint16_t c, Tier tier) const {
        const auto& heap = bins[c].heaps[level(tier)].slots;
        return heap.empty() ? none : heap.front();
    }
    void pin(Slot slot) {
        remove(slot);
        ++cell(slot).pins;
    }
    void release(Slot slot, bool eviction) {
        auto& current = cell(slot);
        if (current.owner == none) return;
        auto& entry = entries[current.owner];
        entry.slot[level(slot.tier)] = none;
        entry.ready[level(slot.tier)] = false;
        current = {};
        if (eviction) ++(slot.tier == Tier::Ram ? totals.evictions_ram : totals.evictions_vram);
    }
    Transfer start(std::uint32_t i, Tier target, std::uint32_t destination, Tier origin, bool background) {
        const auto c = cls(i);
        const Slot slot{target, c, destination};
        remove(slot);
        release(slot, true);
        auto& entry = entries[i];
        Transfer t{++serial, id(i), origin, {}, slot, bins[c].bytes};
        if (origin == Tier::Ram) {
            t.source = Slot{Tier::Ram, c, entry.slot[0]};
            pin(*t.source);
        }
        auto& dst = cell(slot);
        dst.owner = i;
        dst.transfer = t;
        dst.background = background && (target == Tier::Ram || origin == Tier::Ram);
        bins[c].held += dst.background;
        pending.emplace_back(t.id, slot);
        entry.slot[level(target)] = destination;
        return t;
    }
    void unpin(Slot slot) {
        auto& s = cell(slot);
        --s.pins;
        if (s.pins || s.transfer.id) return;
        if (slot.tier == Tier::Ram && entries[s.owner].ready[1]) release(slot, false);
        insert(slot);
    }
    // Every ticket must find 48 free cells whatever the background holds, also after other tickets end.
    bool spare(std::uint16_t c) const {
        const auto& b = bins[c];
        return b.held + std::min<std::size_t>(b.population, 48 * tickets.size()) < b.cells[0].size();
    }
};

Cache::Cache(const Config& config) {
    if (!config.layers || !config.experts || !config.max_open_tickets)
        throw std::invalid_argument("layers, experts and max_open_tickets must be positive");
    if (config.expert_bytes.size() != config.layers)
        throw std::invalid_argument("expert_bytes must have one entry per layer");
    if (!std::isfinite(config.half_life_passes) || config.half_life_passes <= 0 ||
        config.policy > Policy::Predictive || config.mode > Mode::Approximate ||
        !(config.max_skipped_weight >= 0 && config.max_skipped_weight <= 1) ||
        config.min_experts_per_position < 1 || config.min_experts_per_position > 48)
        throw std::invalid_argument("invalid cache policy or parameters");
    auto* s = new Impl;
    try {
        s->cfg = config;
        for (const auto bytes : config.expert_bytes) {
            if (!bytes) throw std::invalid_argument("expert_bytes contains zero");
            auto it = std::find_if(s->bins.begin(), s->bins.end(), [bytes](const auto& b) { return b.bytes == bytes; });
            if (it == s->bins.end()) { s->bins.push_back({bytes, 0, 0, {}, {}}); it = s->bins.end() - 1; }
            s->classes.push_back(static_cast<std::uint16_t>(it - s->bins.begin()));
            it->population += config.experts;
        }
        std::uint64_t total = 0;
        for (const auto& b : s->bins) total += static_cast<std::uint64_t>(b.bytes) * b.population;
        for (int l = 0; l < 2; ++l) {
            const auto budget = l ? config.vram_bytes : config.ram_bytes;
            std::uint64_t reserved = 0;
            for (const auto& b : s->bins)
                if (!l) reserved += static_cast<std::uint64_t>(b.bytes) *
                    std::min(b.population, 48u * config.max_open_tickets);
            if (reserved > budget) throw std::invalid_argument("RAM budget cannot reserve demand slots");
            const auto remaining_total = total - reserved;
            const auto extra_budget = budget - reserved;
            auto remaining = budget;
            for (auto& b : s->bins) {
                const auto minimum = l ? 0u : std::min(b.population, 48u * config.max_open_tickets);
                const auto fraction = remaining_total ? std::min(1.0L, static_cast<long double>(extra_budget) / remaining_total) : 0.0L;
                const auto extra = static_cast<std::uint32_t>(fraction * (b.population - minimum));
                const auto count = minimum + std::min<std::uint64_t>(extra, (remaining - reserved) / b.bytes);
                remaining -= count * b.bytes;
                reserved -= static_cast<std::uint64_t>(minimum) * b.bytes;
                b.cells[l].resize(static_cast<std::size_t>(count));
                auto& heap = b.heaps[l];
                heap.slots.resize(static_cast<std::size_t>(count));
                heap.positions.resize(static_cast<std::size_t>(count));
                for (std::uint32_t i = 0; i < count; ++i) heap.slots[i] = heap.positions[i] = i;
            }
        }
        s->entries.resize(static_cast<std::size_t>(config.layers) * config.experts);
        s->census.resize(s->entries.size());
        for (std::uint32_t i = 0; i < s->entries.size(); ++i)
            s->entries[i].rank = s->rank(i, s->entries[i]);
        s->tickets.resize(config.max_open_tickets);
        std::size_t capacity = 0;
        for (const auto& bin : s->bins) for (const auto& pool : bin.cells) capacity += pool.size();
        s->pending.reserve(capacity);
        if (config.policy == Policy::Predictive) s->edges.resize(1u << 20);
    } catch (...) { delete s; throw; }
    impl_ = s;
}
Cache::~Cache() { delete impl_; }
Cache::Cache(Cache&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}
Cache& Cache::operator=(Cache&& other) noexcept {
    if (this != &other) { delete impl_; impl_ = std::exchange(other.impl_, nullptr); }
    return *this;
}
std::uint16_t Cache::size_class(std::uint16_t layer) const { return impl_->classes.at(layer); }
std::uint16_t Cache::size_class_count() const { return static_cast<std::uint16_t>(impl_->bins.size()); }
std::uint32_t Cache::slot_bytes(std::uint16_t c) const { return impl_->bins.at(c).bytes; }
std::uint32_t Cache::slot_count(Tier tier, std::uint16_t c) const {
    return tier == Tier::Disk ? 0 : static_cast<std::uint32_t>(impl_->bins.at(c).cells[level(tier)].size());
}
std::optional<Slot> Cache::where(ExpertId id) const {
    const auto i = impl_->index(id);
    const auto& e = impl_->entries[i];
    for (int l = 1; l >= 0; --l)
        if (e.ready[l]) return Slot{l ? Tier::Vram : Tier::Ram, impl_->cls(i), e.slot[l]};
    return {};
}
void Cache::begin(std::uint16_t layer, std::span<const Selection> selections, Plan& plan) {
    auto& s = *impl_;
    auto ticket = std::find_if(s.tickets.begin(), s.tickets.end(), [](const auto& t) { return !t.id; });
    if (layer >= s.cfg.layers || selections.empty() || selections.size() > 48 || ticket == s.tickets.end())
        throw std::invalid_argument("invalid layer, selection count or open ticket count");
    struct Group { Item item; double weight = 0; std::uint32_t id = 0; };
    std::array<Group, 48> groups{};
    std::array<unsigned, 48> mapping{}, order{};
    std::array<double, 8> total{}, skipped{};
    std::array<unsigned, 8> count{};
    unsigned used = 0, j = 0;
    for (const auto& x : selections) {
        if (x.position >= 8 || x.expert >= s.cfg.experts || !std::isfinite(x.weight) || x.weight < 0)
            throw std::invalid_argument("invalid selection");
        auto it = std::find_if(groups.begin(), groups.begin() + used, [&](const auto& g) { return g.item.expert == x.expert; });
        if (it == groups.begin() + used) { ++used; it->item.expert = x.expert; it->id = s.index({layer, x.expert}); }
        const auto bit = static_cast<std::uint8_t>(1u << x.position);
        if (it->item.compute_mask & bit) throw std::invalid_argument("duplicate selection");
        it->item.compute_mask |= bit;
        it->weight += x.weight;
        total[x.position] += x.weight;
        ++count[x.position];
        mapping[j] = static_cast<unsigned>(it - groups.begin());
        order[j] = j;
        ++j;
    }
    plan.items.reserve(48);
    plan.transfers.reserve(48);
    plan.items.clear();
    plan.transfers.clear();
    if (s.cfg.mode == Mode::Approximate) {
        std::sort(order.begin(), order.begin() + j, [&](unsigned a, unsigned b) {
            return selections[a].weight == selections[b].weight ?
                selections[a].expert < selections[b].expert : selections[a].weight < selections[b].weight;
        });
        // First what would come from the disk, then what the processor would compute from RAM: both are
        // slow, the disk much more. The share counts everything skipped at the position.
        for (unsigned k = 0; k < 2 * j; ++k) {
            const bool in_ram = k >= j;
            if (in_ram && !(s.cfg.max_ram_skipped > 0)) break;
            const auto r = order[in_ram ? k - j : k];
            const auto& x = selections[r];
            auto& g = groups[mapping[r]];
            const auto& entry = s.entries[g.id];
            if (entry.ready[1] || (entry.slot[0] != none) != in_ram ||
                count[x.position] <= s.cfg.min_experts_per_position ||
                skipped[x.position] + x.weight > total[x.position] * (in_ram ? s.cfg.max_ram_skipped : s.cfg.max_skipped_weight)) continue;
            --count[x.position];
            skipped[x.position] += x.weight;
            const auto bit = static_cast<std::uint8_t>(1u << x.position);
            g.item.compute_mask ^= bit;
            g.item.skip_mask |= bit;
        }
        for (auto& g : groups) if (g.item.compute_mask) {
            g.item.compute_mask |= g.item.skip_mask;
            g.item.skip_mask = 0;
        }
    }
    ++s.clock;
    ++s.totals.passes;
    const auto c = s.classes[layer];
    ticket->id = plan.ticket = ++s.serial;
    ticket->count = 0;
    ticket->size_class = c;
    const auto pin = [&](Slot slot) { s.pin(slot); ticket->slots[ticket->count++] = slot; };
    for (unsigned k = 0; k < used; ++k) {
        auto& g = groups[k];
        auto& e = s.entries[g.id];
        const auto pairs = std::popcount(static_cast<unsigned>(g.item.compute_mask | g.item.skip_mask));
        if (g.item.compute_mask && (e.ready[1] || e.slot[0] != none)) {
            const int l = e.ready[1] ? 1 : 0;
            pin({l ? Tier::Vram : Tier::Ram, c, e.slot[l]});
        }
        const bool duplicate_ram = e.ready[1] && e.ready[0];
        const Slot ram{Tier::Ram, c, e.slot[0]};
        if (duplicate_ram) s.remove(ram);
        const auto decay = s.decay(s.clock - e.last);
        e.frequency = e.frequency * decay + pairs;
        e.weight = e.weight * decay + g.weight;
        e.last = s.clock;
        e.rank = s.rank(g.id, e);
        if (duplicate_ram && !s.cell(ram).pins) s.insert(ram);
        s.totals.selections += pairs;
        s.totals.selected_weight += g.weight;
        auto& seen = s.census[g.id];
        if (!g.item.compute_mask) { seen.skipped += pairs; s.totals.skipped += pairs; s.totals.skipped_weight += g.weight; continue; }
        if (e.ready[1] || e.slot[0] != none) {
            g.item.action = e.ready[1] ? Action::Gpu : e.ready[0] ? Action::Cpu : Action::LoadCpu;
            const int l = e.ready[1] ? 1 : 0;
            g.item.slot = {l ? Tier::Vram : Tier::Ram, c, e.slot[l]};
            g.item.transfer = s.cell(g.item.slot).transfer.id;
            if (l) s.totals.vram_hits += pairs, seen.vram += pairs;
            else if (e.ready[0]) s.totals.ram_hits += pairs, seen.ram += pairs;
            else s.totals.misses += pairs, seen.disk += pairs;
        }
    }
    if (!s.edges.empty()) {
        if ((s.previous_layer + 1) % s.cfg.layers == layer) {
            for (unsigned a = 0; a < s.previous_count; ++a)
                for (unsigned b = 0; b < used; ++b) {
                    auto& edge = s.edge(s.previous[a], groups[b].id);
                    const auto key = ((static_cast<std::uint64_t>(s.previous[a]) << 32) | groups[b].id) + 1;
                    if (edge.key != key) edge = {key, 1};
                    else if (edge.count < none) ++edge.count;
                }
        }
        s.previous_count = used;
        s.previous_layer = layer;
        for (unsigned k = 0; k < used; ++k) s.previous[k] = groups[k].id;
    }
    std::sort(groups.begin(), groups.begin() + used, [](const auto& a, const auto& b) {
        return a.weight == b.weight ? a.id < b.id : a.weight > b.weight;
    });
    for (unsigned k = 0; k < used; ++k) {
        auto& g = groups[k];
        if (!g.item.compute_mask || g.item.action != Action::Skip) continue;
        const auto dest = s.victim(c, Tier::Ram);
        if (dest == none) throw std::logic_error("RAM demand reservation exhausted");
        const auto t = s.start(g.id, Tier::Ram, dest, Tier::Disk, false);
        g.item.action = Action::LoadCpu;
        g.item.slot = t.destination;
        g.item.transfer = t.id;
        pin(t.destination);
        s.totals.misses += std::popcount(g.item.compute_mask);
        s.census[g.id].disk += std::popcount(g.item.compute_mask);
        s.totals.demand_bytes += t.bytes;
        plan.transfers.push_back(t);
    }
    for (const auto action : {Action::Gpu, Action::Cpu, Action::LoadCpu, Action::Skip})
        for (unsigned k = 0; k < used; ++k)
            if (groups[k].item.action == action) plan.items.push_back(groups[k].item);
}
void Cache::finish_transfer(std::uint64_t id, bool ok) {
    auto& s = *impl_;
    const auto it = std::lower_bound(s.pending.begin(), s.pending.end(), id,
        [](const auto& record, auto value) { return record.first < value; });
    if (it == s.pending.end() || it->first != id) throw std::invalid_argument("unknown transfer");
    auto& cell = s.cell(it->second);
    const auto t = std::exchange(cell.transfer, {});
    s.pending.erase(it);
    s.bins[t.destination.size_class].held -= std::exchange(cell.background, false);
    auto& e = s.entries[cell.owner];
    if (ok) {
        e.ready[level(t.destination.tier)] = true;
        if (e.ready[1] && e.ready[0] && !t.source) {
            const Slot ram{Tier::Ram, t.destination.size_class, e.slot[0]};
            if (!s.cell(ram).pins) {
                s.remove(ram);
                s.release(ram, false);
                s.insert(ram);
            }
        }
    } else {
        ++s.totals.failed_transfers;
        e.slot[level(t.destination.tier)] = none;
        if (!cell.pins) cell = {};
    }
    if (t.source) s.unpin(*t.source);
    if (!cell.pins) s.insert(t.destination);
}
void Cache::end(std::uint64_t id) {
    auto& s = *impl_;
    if (id) for (auto& t : s.tickets) if (t.id == id) {
        for (unsigned i = 0; i < t.count; ++i) {
            const auto slot = t.slots[i];
            auto& cell = s.cell(slot);
            if (cell.owner != none && !cell.transfer.id &&
                s.entries[cell.owner].slot[level(slot.tier)] != slot.index) {
                if (!--cell.pins) { cell = {}; s.insert(slot); }
            } else s.unpin(slot);
        }
        t.id = 0;
        return;
    }
    throw std::invalid_argument("unknown ticket");
}
void Cache::warm_up(std::vector<Transfer>& out) {
    auto& s = *impl_;
    out.clear();
    std::vector<std::uint32_t> order(s.entries.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<std::uint32_t>(i);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        const auto x = s.score(a), y = s.score(b);
        return x == y ? a < b : x > y;
    });
    std::vector<std::array<std::uint32_t, 2>> next(s.bins.size());
    for (auto i : order) {
        if (s.entries[i].slot[0] != none || s.entries[i].slot[1] != none) continue;
        const auto c = s.cls(i);
        for (int l = 1; l >= 0; --l) {
            if (!l && !s.spare(c)) continue;
            auto& pool = s.bins[c].cells[l];
            auto& cursor = next[c][l];
            while (cursor < pool.size() && pool[cursor].owner != none) ++cursor;
            if (cursor == pool.size()) continue;
            const auto t = s.start(i, l ? Tier::Vram : Tier::Ram, cursor++, Tier::Disk, true);
            s.totals.prefetch_bytes += t.bytes;
            out.push_back(t);
            break;
        }
    }
}
void Cache::background(std::uint16_t layer, std::uint64_t budget, std::vector<Transfer>& out) {
    auto& s = *impl_;
    if (layer >= s.cfg.layers) throw std::invalid_argument("invalid background layer");
    out.clear();
    const auto c = s.classes[layer];
    const auto bytes = s.bins[c].bytes;
    auto& ranked = s.ranked;
    ranked.clear();
    for (std::uint32_t x = 0; x < s.cfg.experts; ++x) {
        const auto i = s.index({layer, static_cast<std::uint16_t>(x)});
        ranked.emplace_back(s.score(i) + s.prediction(i), i);
    }
    std::sort(ranked.begin(), ranked.end(), [](auto a, auto b) {
        return a.first == b.first ? a.second < b.second : a.first > b.first;
    });
    for (auto [benefit, i] : ranked) {
        if (budget < bytes) break;
        const auto& e = s.entries[i];
        if (e.slot[1] != none || !e.last) continue;
        const bool promote = e.ready[0];
        if (!promote && (e.slot[0] != none || !s.spare(c))) continue;
        const auto tier = promote ? Tier::Vram : Tier::Ram;
        const auto pick = s.victim(c, tier);
        if (pick == none) continue;
        const auto& slot = s.bins[c].cells[level(tier)][pick];
        const auto cost = slot.owner == none ? 0.0 : s.score(slot.owner) * (promote ? 1.25 : 1.1);
        if (benefit <= cost || (promote && !s.spare(c))) continue;
        out.push_back(s.start(i, tier, pick, promote ? Tier::Ram : Tier::Disk, true));
        (promote ? s.totals.promoted_bytes : s.totals.prefetch_bytes) += bytes;
        budget -= bytes;
    }
}
void Cache::set_mode(Mode mode, float weight) {
    if (mode > Mode::Approximate || !(weight >= 0 && weight <= 1)) throw std::invalid_argument("invalid mode or weight");
    impl_->cfg.mode = mode;
    impl_->cfg.max_skipped_weight = weight;
}
void Cache::set_ram_skip(float share) {
    if (!(share >= 0 && share <= 1)) throw std::invalid_argument("invalid share");
    impl_->cfg.max_ram_skipped = share;
}
Stats Cache::stats() const { return impl_->totals; }
const std::vector<Census>& Cache::census() const { return impl_->census; }
void Cache::reset_stats() { impl_->totals = {}; }

namespace {
std::uint64_t checksum(std::span<const std::uint8_t> data) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto byte : data) hash = (hash ^ byte) * 1099511628211ULL;
    return hash;
}
}
std::vector<std::uint8_t> Cache::save_usage() const {
    const auto& s = *impl_;
    std::vector<std::uint8_t> data{'E','U','S','1'};
    const auto put = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) data.push_back(static_cast<std::uint8_t>(value >> (i * 8)));
    };
    put(s.cfg.layers); put(s.cfg.experts); put(s.clock);
    for (auto bytes : s.cfg.expert_bytes) put(bytes);
    for (const auto& e : s.entries) {
        put(e.last); put(std::bit_cast<std::uint64_t>(e.frequency)); put(std::bit_cast<std::uint64_t>(e.weight));
    }
    put(s.edges.size());
    for (const auto& e : s.edges) { put(e.key); put(e.count); }
    put(checksum(data));
    return data;
}
bool Cache::load_usage(std::span<const std::uint8_t> data) {
    auto& s = *impl_;
    if (data.size() != 44 + 8 * s.classes.size() + 24 * s.entries.size() + 16 * s.edges.size() ||
        data[0] != 'E' || data[1] != 'U' || data[2] != 'S' || data[3] != '1') return false;
    std::size_t cursor = data.size() - 8;
    const auto get = [&]() {
        std::uint64_t value = 0;
        for (unsigned i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[cursor++]) << (8 * i);
        return value;
    };
    if (get() != checksum(data.first(data.size() - 8))) return false;
    cursor = 4;
    if (get() != s.cfg.layers || get() != s.cfg.experts) return false;
    const auto clock = get();
    for (const auto bytes : s.cfg.expert_bytes) if (get() != bytes) return false;
    auto entries = s.entries;
    for (std::uint32_t i = 0; i < entries.size(); ++i) {
        auto& e = entries[i];
        e.last = get(); e.frequency = std::bit_cast<double>(get()); e.weight = std::bit_cast<double>(get());
        if (e.last > clock || !std::isfinite(e.frequency) || !std::isfinite(e.weight) ||
            e.frequency < 0 || e.weight < 0) return false;
        e.rank = s.rank(i, e);
    }
    if (get() != s.edges.size()) return false;
    auto edges = s.edges;
    for (auto& e : edges) {
        e.key = get(); const auto count = get();
        if (count > none || (e.key == 0) != (count == 0)) return false;
        e.count = static_cast<std::uint32_t>(count);
    }
    s.clock = clock;
    s.entries.swap(entries);
    for (auto& bin : s.bins) {
        for (int l = 0; l < 2; ++l) {
            auto& heap = bin.heaps[l];
            std::sort(heap.slots.begin(), heap.slots.end(),
                [&](auto a, auto b) { return s.earlier(bin, l, a, b); });
            for (std::uint32_t i = 0; i < heap.slots.size(); ++i) heap.positions[heap.slots[i]] = i;
        }
    }
    s.edges.swap(edges);
    s.previous_count = 0;
    return true;
}
}
