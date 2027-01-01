#include "simulation.h"
#include <array>
#include <iostream>

using namespace eng::mem;
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("expert store test assertion failed"); }
void layer(ExpertStore& store, simulation::Gpu& gpu, unsigned layer_num, std::span<const eng::cache::Selection> input,
           bool inspect_blocking, bool keep_gpu) {
    store.begin(static_cast<std::uint16_t>(layer_num), input);
    if (inspect_blocking) require(store.next_would_block());
    Ready ready;
    unsigned computed = 0;
    while (store.next(ready)) {
        const auto expected = simulation::pattern({static_cast<std::uint16_t>(layer_num), ready.expert});
        const auto& l = ready.layout;
        const auto* data = ready.on_gpu ? gpu.populated.at({ready.slot.size_class, ready.slot.index}).data() : ready.data;
        for (const auto start : {l.gate, l.up, l.down})
            for (unsigned i = 0; i < 4; ++i) require(data[start + i] == expected);
        if (ready.on_gpu) require(l.gate % 256 == 0 && l.up % 256 == 0 && l.down % 256 == 0);
        ++computed;
    }
    require(computed == input.size() && store.skipped().empty());
    store.end(keep_gpu ? gpu.flush() : 0);
}
}
int main() try {
    Config options;
    options.cache.layers = 2;
    options.cache.experts = 64;
    options.cache.expert_bytes = {4096, 4096};
    options.cache.ram_bytes = 4096 * 104;
    options.cache.vram_bytes = 4096 * 10;
    simulation::Time clock;
    simulation::Disk disk(clock, 2500, 30);
    simulation::Gpu gpu(clock, 5500, 15);
    ExpertStore store(options, disk, gpu);
    require(store.ram_reserved_bytes() >= 4096 * 96);
    std::array<eng::cache::Selection, 2> selections{{{52, 0, .6f}, {53, 0, .4f}}};
    layer(store, gpu, 0, selections, true, true);
    layer(store, gpu, 0, selections, false, true);
    layer(store, gpu, 0, selections, false, true);
    require(store.timing().demand_reads == 2);
    store.warm_up();
    selections = {{{0, 0, .6f}, {1, 0, .4f}}};
    layer(store, gpu, 0, selections, false, false);
    require(store.cache_stats().vram_hits == 2);

    disk.fail_every = 1;
    selections = {{{60, 0, .6f}, {61, 0, .4f}}};
    store.begin(1, selections);
    Ready item;
    bool caught = false;
    try { static_cast<void>(store.next(item)); }
    catch (const std::runtime_error&) { caught = true; }
    require(caught && store.timing().retries > 0);
    store.abort(0);
    disk.fail_every = 0;
    layer(store, gpu, 1, selections, false, false);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
