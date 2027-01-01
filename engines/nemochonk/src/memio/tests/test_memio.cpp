// usage: memio_test <scratch directory> [--validation] [--real <model directory> <engram file>]
#include <algorithm>
#include <atomic>
#include <fstream>
#include <map>
#include <set>
#include <thread>

#include "eng/memio/memio.h"
#include "synthetic.h"
#include "util.h"

using namespace vkt;
using namespace eng;
namespace fs = std::filesystem;

static std::vector<char> slurp(const fs::path& p) {
    std::vector<char> b(fs::file_size(p));
    std::ifstream(p, std::ios::binary).read(b.data(), static_cast<std::streamsize>(b.size()));
    return b;
}
struct Pages {
    std::vector<std::byte> raw;
    std::byte* p;
    explicit Pages(std::size_t n) : raw(n + 4096), p(raw.data() + (4096 - reinterpret_cast<std::uintptr_t>(raw.data()) % 4096) % 4096) {}
};
using Bytes = std::function<std::vector<char>(cache::ExpertId, int)>;   // matrix 0..2 of an expert

static bool same(const std::byte* slot, const mem::Layout& l, cache::ExpertId e, const Bytes& truth) {
    const std::uint32_t at[3] = {l.gate, l.up, l.down}, n[3] = {l.gate_bytes, l.up_bytes, l.down_bytes};
    for (int p = 0; p < 3; ++p) {
        const auto t = truth(e, p);
        if (t.size() != n[p] || std::memcmp(slot + at[p], t.data(), n[p])) return false;
    }
    return true;
}

static void disk_storm(const gguf::Model& m, const Bytes& truth, int layers, int experts, Rng& r) {
    std::atomic<int> fault{0};
    io::Config ic;
    ic.fault_hook = [&](const io::FaultPoint&) {
        io::Fault f;
        if (fault && ++fault % 50 == 0) f.error = 23;
        return f;
    };
    io::IoEngine engine(ic);
    constexpr int kSlots = 24;
    std::size_t cap = 0;
    for (int l = 0; l < layers; ++l) cap = std::max<std::size_t>(cap, memio::expert_slot_bytes(m, l));
    Pages mem(cap * kSlots);
    std::uint64_t id = 0;
    std::size_t ok = 0, bad = 0;
    for (int phase = 0; phase < 2; ++phase) {
        memio::ExpertDisk disk(engine, m);
        fault = phase;
        std::map<std::uint64_t, std::pair<int, cache::ExpertId>> open;
        std::set<std::uint64_t> cancelled;
        std::vector<int> free;
        for (int i = 0; i < kSlots; ++i) free.push_back(i);
        for (int step = 0; step < 6000; ++step) {
            while (!free.empty() && r.bits() % 4) {
                const cache::ExpertId e{static_cast<std::uint16_t>(r.bits() % layers), static_cast<std::uint16_t>(r.bits() % 5 ? r.bits() % experts : experts - 1)};
                disk.read(++id, e, mem.p + cap * free.back(), memio::expert_slot_bytes(m, e.layer), static_cast<mem::Urgency>(r.bits() % 3));
                open[id] = {free.back(), e};
                free.pop_back();
            }
            if (r.bits() % 5 == 0 && !open.empty()) {
                const auto it = std::next(open.begin(), static_cast<std::ptrdiff_t>(r.bits() % open.size()));
                if (r.bits() % 2) disk.cancel(it->first), cancelled.insert(it->first);
                else disk.set_urgency(it->first, static_cast<mem::Urgency>(r.bits() % 3));
            }
            mem::Completion c;
            if (!disk.next(c, r.bits() % 2 ? 0 : 1000)) continue;
            CHECK(open.count(c.id));
            const auto [slot, e] = open[c.id];
            if (c.ok) { CHECK(same(mem.p + cap * slot, c.layout, e, truth)); ++ok; }
            else { CHECK(phase == 1 || cancelled.count(c.id)); CHECK(!c.error.empty()); ++bad; }
            open.erase(c.id);
            free.push_back(slot);
        }
        // The destructor must cope with reads in flight.
    }
    std::printf("disk: %zu experts read and compared, %zu cancelled or failed\n", ok, bad);
    memio::ExpertDisk disk(engine, m);
    fault = 0;
    disk.wake();
    mem::Completion c;
    const auto t = std::chrono::steady_clock::now();
    CHECK(!disk.next(c, 5000));                          // woken before waiting
    std::thread waker([&] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); disk.wake(); });
    CHECK(!disk.next(c, 5000));
    waker.join();
    CHECK(std::chrono::steady_clock::now() - t < std::chrono::seconds(2));
}

// Everything together behind the real store: each ready expert must hold its own bytes.
static void store(Device& dev, const gguf::Model& m, const Bytes& truth, int layers, int experts, Rng& r, std::uint64_t vram, std::uint64_t ram, int passes) {
    io::IoEngine engine;
    memio::ExpertDisk disk(engine, m);
    mem::Config c;
    c.cache.layers = static_cast<std::uint16_t>(layers), c.cache.experts = static_cast<std::uint16_t>(experts);
    for (int l = 0; l < layers; ++l) c.cache.expert_bytes.push_back(memio::expert_slot_bytes(m, l));
    c.cache.vram_bytes = vram, c.cache.ram_bytes = ram;
    memio::ExpertGpu gpu(dev, c.cache, 16ull << 20);
    auto readback = must(dev.buffer(64ull << 20, Memory::Readback), "readback");
    auto cmd = must(dev.cmd(0), "cmd");
    auto shadow = must(dev.buffer(64, Memory::Device), "shadow");
    auto down = must(Transfers::create(dev), "transfers");
    std::size_t on_gpu = 0, on_cpu = 0;
    {
        mem::ExpertStore s(c, disk, gpu);
        const auto t = std::chrono::steady_clock::now();
        s.warm_up();
        std::printf("warm-up: %.2f GB in %.2f s\n", static_cast<double>(gpu.vram_bytes() + s.ram_reserved_bytes()) / 1e9,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        for (int pass = 0; pass < passes; ++pass)
            for (int l = 0; l < layers; ++l) {
                if (pass == passes / 2 && l == 0) s.set_mode(cache::Mode::Approximate, .35f);
                std::vector<cache::Selection> sel;
                const int npos = 1 + static_cast<int>(r.bits() % 4);
                for (int p = 0; p < npos; ++p) {
                    std::set<int> es;
                    while (es.size() < 3) es.insert(static_cast<int>(std::min(r.bits() % experts, r.bits() % experts)));
                    for (int e : es) sel.push_back({static_cast<std::uint16_t>(e), static_cast<std::uint8_t>(p), .5f});
                }
                s.begin(static_cast<std::uint16_t>(l), sel);
                mem::Ready e;
                mem::Fence last = 0;
                while (s.next(e)) {
                    const cache::ExpertId id{static_cast<std::uint16_t>(l), e.expert};
                    if (!e.on_gpu) { CHECK(same(e.data, e.layout, id, truth)); ++on_cpu; continue; }
                    ++on_gpu;
                    // Read the slot back through a compute-queue shader-visible copy.
                    const std::uint64_t base = gpu.address(e.slot);
                    const std::uint32_t at[3] = {e.layout.gate, e.layout.up, e.layout.down}, n[3] = {e.layout.gate_bytes, e.layout.up_bytes, e.layout.down_bytes};
                    must(cmd.begin(), "begin");
                    for (int p = 0; p < 3; ++p) cmd.copy(gpu.buffer_of(base + at[p]), gpu.offset_of(base + at[p]), readback, std::uint64_t{at[p]}, n[p]);
                    cmd.barrier();
                    must(cmd.end(), "end");
                    const Ticket wait = gpu.visible();
                    const Ticket ticket = must(dev.submit(0, cmd, {&wait, 1}), "submit");
                    last = gpu.note(ticket);
                    must(dev.wait(ticket), "wait");
                    CHECK(same(static_cast<const std::byte*>(readback.mapped()), e.layout, id, truth));
                }
                s.end(last);
                s.background(static_cast<std::uint16_t>((l + 1) % layers));
                if (g_failures > 10) return;
            }
        const auto t2 = s.timing();
        std::printf("store: %zu experts checked in VRAM, %zu in RAM; %llu promotions, %llu demand reads\n", on_gpu, on_cpu,
                    static_cast<unsigned long long>(t2.promotions), static_cast<unsigned long long>(t2.demand_reads));
    }
}

static void engram(const gguf::Model& m, std::uint64_t ram, std::size_t batch, int rounds, Rng& r) {
    io::IoEngine engine;
    memio::EngramReader reader(engine, m, ram);
    model::FileEngramProvider truth(m, std::make_shared<model::CachedFileReader>(m));
    const auto& t = m.at("per_layer_token_embd.weight");
    const std::uint64_t rows = t.dims[1];
    const std::size_t width = t.dims[0];
    std::atomic<bool> stop{false};
    std::thread other([&] {
        Rng q(5);
        while (!stop) {
            std::vector<std::uint64_t> v;
            for (int i = 0; i < 48; ++i) v.push_back(q.bits() % rows);
            reader.prefetch(v);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });
    std::vector<float> a(batch * width), b(batch * width);
    for (int i = 0; i < rounds; ++i) {
        std::vector<std::uint64_t> v;
        for (std::size_t k = 0; k < batch; ++k)
            v.push_back(k && r.bits() % 4 == 0 ? std::min(rows - 1, v.back() + r.bits() % 3) : k && r.bits() % 6 == 0 ? v[r.bits() % k] : r.bits() % rows);
        if (i % 2) reader.prefetch(v);
        reader.read(v, a.data());
        truth.read(v, b.data());
        CHECK(!std::memcmp(a.data(), b.data(), a.size() * 4));
    }
    stop = true;
    other.join();
    const auto s = reader.stats();
    std::printf("engram: %llu rows, %llu found in RAM, %llu reads\n", static_cast<unsigned long long>(s.rows), static_cast<unsigned long long>(s.ram_hits),
                static_cast<unsigned long long>(s.disk_reads));
}

static int run(int argc, char** argv) {
    const Args args(argc, argv);
    Rng r(17);
    auto dev = must(Device::create(device_options(args)), "device");
    if (args.has("--real")) {
        const fs::path dir = args.value("--real");
        const auto at = std::find(args.rest.begin(), args.rest.end(), "--real");
        auto m = gguf::Model::open(dir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf", {}, fs::path(*(at + 2)));
        auto files = std::make_shared<model::CachedFileReader>(m);
        const Bytes truth = [&](cache::ExpertId e, int p) {
            const char* names[3] = {"gate", "up", "down"};
            const auto g = gguf::Model::expert(m.at("blk." + std::to_string(e.layer) + ".ffn_" + names[p] + "_exps.weight"), e.expert);
            std::vector<char> b(g.size);
            files->read({g.file, g.offset, g.size, b.data()});
            return b;
        };
        store(*dev, m, truth, 40, 384, r, 2ull << 30, 12ull << 30, 3);
        engram(m, 64ull << 20, 384, 3, r);
        return finish(*dev, args);
    }
    Synthetic syn;
    syn.layers = 9, syn.experts = 40, syn.ffn = 96;
    const fs::path file = fs::path(args.rest.at(0)) / (args.validation ? "memio_v.gguf" : "memio.gguf");
    syn.write(file);
    {
        const auto bytes = slurp(file);
        auto m = gguf::Model::open(file);
        const Bytes truth = [&](cache::ExpertId e, int p) {
            const char* names[3] = {"gate", "up", "down"};
            const auto g = gguf::Model::expert(m.at("blk." + std::to_string(e.layer) + ".ffn_" + names[p] + "_exps.weight"), e.expert);
            return std::vector<char>(bytes.begin() + static_cast<std::ptrdiff_t>(g.offset), bytes.begin() + static_cast<std::ptrdiff_t>(g.offset + g.size));
        };
        disk_storm(m, truth, 9, 40, r);
        store(*dev, m, truth, 9, 40, r, 60ull * 53000, 200ull * 53000, args.validation ? 20 : 300);
        engram(m, 1 << 12, 40, 200, r);
        engram(m, 1 << 20, 200, 200, r);
        bool threw = false;
        try {
            io::IoEngine e2;
            fs::rename(file, file.string() + "x");
            memio::ExpertDisk d(e2, m);
        } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("memio") != std::string::npos; }
        fs::rename(file.string() + "x", file);
        CHECK(threw);
    }
    fs::remove(file);
    return finish(*dev, args);
}

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("FATAL %s\n", e.what()); return 1; }
}
