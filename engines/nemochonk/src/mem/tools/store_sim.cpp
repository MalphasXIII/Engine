#include "../tests/simulation.h"
#include "eng/cache/trace.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <string>

int main(int argc, char** argv) try {
    std::cout << "SIMULATION, pas une mesure\n";
    if (argc < 2) throw std::invalid_argument("store_sim TRACE [--ssd-mb-s N] [--ssd-us N] [--gpu-mb-s N] [--gpu-us N] [--layer-us N]");
    const auto trace = eng::cache::read_trace(argv[1]);
    double ssd = 2400, ssd_us = 45, gpu_rate = 6500, gpu_us = 20, layer_us = 1000;
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) throw std::invalid_argument("missing simulation option");
        const auto x = std::stod(argv[i]);
        if (!(x > 0) || !std::isfinite(x)) throw std::invalid_argument("invalid simulation value");
        if (key == "--ssd-mb-s") ssd = x;
        else if (key == "--ssd-us") ssd_us = x;
        else if (key == "--gpu-mb-s") gpu_rate = x;
        else if (key == "--gpu-us") gpu_us = x;
        else if (key == "--layer-us") layer_us = x;
        else throw std::invalid_argument("unknown simulation option");
    }
    if (!trace.layers || trace.layers > 65535 || !trace.experts || trace.experts > 65535)
        throw std::invalid_argument("trace dimensions out of range");
    eng::mem::Config cfg;
    cfg.cache.layers = static_cast<std::uint16_t>(trace.layers);
    cfg.cache.experts = static_cast<std::uint16_t>(trace.experts);
    cfg.cache.expert_bytes.assign(trace.layers, 4096);
    cfg.cache.ram_bytes = 4096ull * 7509;
    cfg.cache.vram_bytes = 4096ull * 1365;
    simulation::Time time;
    simulation::Disk disk(time, ssd, ssd_us);
    simulation::Gpu gpu(time, gpu_rate, gpu_us);
    disk.modeled_bytes = gpu.modeled_bytes = 6ull << 20;
    eng::mem::ExpertStore store(cfg, disk, gpu);
    store.warm_up();
    const auto warm = time.now;
    const auto warm_disk_wait = disk.waited;
    const auto warm_gpu_wait = gpu.waited;
    std::set<std::uint32_t> passes;
    for (const auto& record : trace.records) {
        store.begin(record.layer, record.selections);
        eng::mem::Ready expert;
        while (store.next(expert)) {}
        time.now += layer_us;
        store.end(gpu.flush());
        store.background(static_cast<std::uint16_t>((record.layer + 1) % trace.layers));
        passes.insert(record.pass);
    }
    const auto interval = time.now - warm;
    std::cout << "estimated tokens/s " << (interval > 0 ? static_cast<double>(passes.size()) * 1e6 / interval : 0.) << '\n'
              << "simulated SSD wait us " << disk.waited - warm_disk_wait << "\nsimulated GPU wait us " << gpu.waited - warm_gpu_wait
              << "\nSSD bytes including warm up " << disk.bytes << "\nVRAM copy bytes including warm up " << gpu.bytes << '\n';
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
