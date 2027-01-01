// Everything a GpuModel needs, built from a file and two memory budgets. Tests, tools and benchmark.
#pragma once
#include <memory>

#include "eng/gmodel/gpu_model.h"
#include "eng/par/pool.h"
#include "util.h"

namespace eng::gmodel {

struct RigOptions {
    std::uint64_t vram_experts = 0, ram_experts = 0;
    Options model;
    io::FaultHook fault;
    std::uint64_t dense_bytes = 8ull << 20;
    std::uint64_t engram_ram = 256ull << 20;
    approx::Config chooser;
    int threads = 0;
    double half_life = 0;                         // of the expert usage, in layer passes; 0: the default
};

inline cache::Config cache_config(const gguf::Model& file, const model::Config& c, std::uint64_t vram, std::uint64_t ram) {
    cache::Config k;
    k.layers = static_cast<std::uint16_t>(c.n_layers), k.experts = static_cast<std::uint16_t>(c.n_experts);
    for (int l = 0; l < c.n_layers; ++l) k.expert_bytes.push_back(memio::expert_slot_bytes(file, l));
    k.vram_bytes = vram, k.ram_bytes = ram;
    return k;
}
inline io::Config io_config(io::FaultHook f) {
    io::Config c;
    c.fault_hook = std::move(f);
    return c;
}

struct Rig {
    model::Config cfg;
    std::unique_ptr<vk::Kernels> kernels;
    std::unique_ptr<gops::StreamOps> stream;
    std::unique_ptr<gops::DenseRunner> dense;
    std::unique_ptr<gattn::AttentionCore> core;
    io::IoEngine io;
    memio::ExpertDisk disk;
    memio::ExpertGpu gpu;
    memio::EngramReader engram;
    par::Pool pool;
    cpuexp::CpuExperts cpu;
    mem::ExpertStore store;
    approx::Chooser chooser;
    std::unique_ptr<GpuModel> model;

    static gops::Shape shape(const model::Config& c) {
        return {static_cast<std::uint32_t>(c.dim), static_cast<std::uint32_t>(c.hc), static_cast<std::uint32_t>(c.n_experts), static_cast<std::uint32_t>(c.sinkhorn_iters), c.norm_eps, c.hc_eps};
    }
    static mem::Config store_config(cache::Config c, double half_life) {
        mem::Config m;
        if (half_life > 0) c.half_life_passes = half_life;
        m.cache = std::move(c);
        return m;
    }
    static approx::Config choices(approx::Config a, const model::Config& c) {
        a.active = static_cast<std::uint8_t>(c.n_active), a.route_scale = c.route_scale;
        return a;
    }
    static par::Config threads(int n) {
        par::Config c;
        c.threads = n;
        return c;
    }

    Rig(vk::Device& dev, const gguf::Model& file, const RigOptions& o)
        : cfg(model::Config::from_gguf(file)),
          kernels(vkt::must(vk::Kernels::create(dev), "kernels")),
          stream(vkt::must(gops::StreamOps::create(*kernels, shape(cfg)), "stream")),
          dense(vkt::must(gops::DenseRunner::create(*kernels, {40, o.dense_bytes, 3}), "dense")),
          core(vkt::must(gattn::AttentionCore::create(*kernels), "attention core")),
          io(io_config(o.fault)),
          disk(io, file),
          gpu(dev, cache_config(file, cfg, o.vram_experts, o.ram_experts)),
          engram(io, file, o.engram_ram),
          pool(threads(o.threads)),
          cpu(pool, {static_cast<std::uint32_t>(cfg.dim), static_cast<std::uint32_t>(cfg.ffn_dim), 48, 10.0f}),
          store(store_config(cache_config(file, cfg, o.vram_experts, o.ram_experts), o.half_life), disk, gpu),
          chooser(choices(o.chooser, cfg)) {
        load(dev, file, o.model, {});
    }
    void load(vk::Device& dev, const gguf::Model& file, const Options& o, const core::Progress& progress) {
        model.reset();
        model = std::make_unique<GpuModel>(Parts{dev, *kernels, *stream, *dense, *core, file, io, store, gpu, cpu, engram, chooser}, o, progress);
    }
};

}  // namespace eng::gmodel
