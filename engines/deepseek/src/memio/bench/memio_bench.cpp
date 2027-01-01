// usage: memio_bench <shard 1> <engram file>: throughput of the real SSD, copies to VRAM, Engram latency.
#include <algorithm>
#include <chrono>

#include "eng/memio/memio.h"
#include "util.h"

using namespace vkt;
using namespace eng;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    auto m = gguf::Model::open(argv[1], {}, std::filesystem::path(argv[2]));
    io::IoEngine engine;
    Rng r(static_cast<std::uint64_t>(Clock::now().time_since_epoch().count()));
    const std::size_t cap = memio::expert_slot_bytes(m, 5);
    std::vector<std::byte> raw(cap * 8 + 4096);
    std::byte* base = raw.data() + (4096 - reinterpret_cast<std::uintptr_t>(raw.data()) % 4096) % 4096;
    {
        memio::ExpertDisk disk(engine, m);
        std::uint64_t bytes = 0, id = 0;
        const auto t = Clock::now();
        for (int i = 0; i < 8; ++i) disk.read(++id, {5, static_cast<std::uint16_t>(r.bits() % 384)}, base + cap * i, cap, mem::Urgency::Demand);
        for (int n = 0; n < 600; ++n) {
            mem::Completion c;
            while (!disk.next(c, 1000)) {}
            bytes += c.layout.gate_bytes + c.layout.up_bytes + c.layout.down_bytes;
            const int slot = static_cast<int>((c.id - 1) % 8);
            if (n < 592) { id = c.id + 8; disk.read(id, {5, static_cast<std::uint16_t>(r.bits() % 384)}, base + cap * slot, cap, mem::Urgency::Demand); }
        }
        std::printf("experts, 8 in flight: %.2f GB/s\n", static_cast<double>(bytes) / 1e9 / since(t));
    }
    {
        auto dev = must(Device::create(), "device");
        cache::Config c;
        c.layers = 1, c.experts = 384, c.expert_bytes = {static_cast<std::uint32_t>(cap)}, c.vram_bytes = 256 * cap, c.ram_bytes = 384 * cap;
        memio::ExpertGpu gpu(*dev, c);
        const std::uint32_t n = static_cast<std::uint32_t>(cap / 3 / 4 * 4);
        const mem::Layout l{0, n, 2 * n, n, n, n};
        double call = 0;
        const auto t = Clock::now();
        for (int i = 0; i < 600; ++i) {
            const auto t1 = Clock::now();
            gpu.copy({cache::Tier::Vram, 0, static_cast<std::uint32_t>(i % 200)}, base + cap * (i % 8), l, l);
            if (i % 4 == 3) gpu.flush();
            call += since(t1);
        }
        gpu.wait(gpu.flush());
        std::printf("copies: %.2f GB/s, %.1f us per call\n", 600.0 * 3 * n / 1e9 / since(t), call / 600 * 1e6);
    }
    memio::EngramReader e(engine, m);
    const std::uint64_t rows = m.at("per_layer_token_embd.weight").dims[1];
    std::vector<float> out(384 * 256);
    std::vector<double> cold, warm;
    for (int i = 0; i < 40; ++i) {
        std::vector<std::uint64_t> v;
        for (int k = 0; k < 384; ++k) v.push_back(r.bits() % rows);
        auto t = Clock::now();
        e.read(v, out.data());
        cold.push_back(since(t));
        t = Clock::now();
        e.read(v, out.data());
        warm.push_back(since(t));
    }
    std::sort(cold.begin(), cold.end()), std::sort(warm.begin(), warm.end());
    std::printf("384 Engram rows: %.2f ms from the SSD (median), %.0f us from RAM\n", cold[20] * 1e3, warm[20] * 1e6);
    return 0;
}
