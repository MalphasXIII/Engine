// vk_bench [transfer] [busy] [latency] [vram] [kernels] [expert] [--quick] [--reps N]
// vk_bench isa TYPE ACT BATCH SUBGROUP [COMPACT]   prints the compiler's statistics and ISA
// Every figure is "median [min .. max]" over the repetitions. GB = 1e9 bytes.
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <functional>

#include "shaders_embedded.h"
#include "util.h"
#include "vk/transfer.h"

using namespace vkt;
using Clock = std::chrono::steady_clock;

namespace {

int g_reps = 9;
bool g_quick = false;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Stat {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double at(double q) { std::sort(v.begin(), v.end()); return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)]; }
    std::string str(const char* fmt = "%.2f") {
        char b[128], f[64];
        std::snprintf(f, sizeof f, "%s [%s .. %s]", fmt, fmt, fmt);
        std::snprintf(b, sizeof b, f, at(0.5), at(0), at(1));
        return b;
    }
};

struct HostBlock {   // page-aligned ordinary memory, all pages touched
    void* p;
    size_t n;
    explicit HostBlock(size_t bytes) : p(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)), n(bytes) {
        if (!p) { std::printf("FATAL VirtualAlloc\n"); std::exit(1); }
        for (size_t i = 0; i < n; i += 8) *reinterpret_cast<uint64_t*>(static_cast<char*>(p) + i) = i * 0x9e3779b97f4a7c15ull;
    }
    ~HostBlock() { VirtualFree(p, 0, MEM_RELEASE); }
};

Cmd recorded(Device& d, uint32_t queue, const std::function<void(Cmd&)>& f) {
    Cmd c = must(d.cmd(queue), "cmd");
    must(c.begin(), "begin");
    f(c);
    must(c.end(), "end");
    return c;
}

// ---- transfers -------------------------------------------------------------------------------

constexpr uint64_t kHost = 256ull << 20;

// One submission per copy, `count` copies in flight back to back; seconds from first submit to last completion.
double copy_run(Device& d, uint32_t queue, std::vector<Cmd>& cmds) {
    const auto t0 = Clock::now();
    Ticket t;
    for (Cmd& c : cmds) t = must(d.submit(queue, c), "submit");
    must(d.wait(t), "wait");
    return since(t0);
}

std::vector<Cmd> copy_cmds(Device& d, uint32_t queue, const Buffer& from, Buffer& to, uint64_t size) {
    const uint64_t count = std::clamp<uint64_t>(kHost / size, 1, g_quick ? 64 : 512);
    std::vector<Cmd> v;
    for (uint64_t i = 0; i < count; ++i)
        v.push_back(recorded(d, queue, [&](Cmd& c) { c.copy(from, i * size % from.size(), to, i * size % to.size(), size); }));
    return v;
}

void bench_transfer(Device& d) {
    std::printf("\n== transfers, idle GPU: GB/s, one submission per copy, several in flight ==\n");
    Buffer vram = must(d.buffer(kHost, Memory::Device, "vram"), "vram");
    Buffer up = must(d.buffer(kHost, Memory::Upload, "up"), "up"), down = must(d.buffer(kHost, Memory::Readback, "down"), "down");
    HostBlock host(kHost);
    std::memcpy(up.mapped(), host.p, kHost);
    std::memset(down.mapped(), 1, kHost);
    const bool can_import = d.info().host_import;
    Buffer imported;
    if (can_import) imported = must(d.import_host(host.p, host.n), "import");
    const uint32_t dma = d.transfer_queue();
    for (uint64_t size : {64ull << 10, 256ull << 10, 1ull << 20, 4ull << 20, 16ull << 20, 64ull << 20}) {
        struct Way { const char* name; uint32_t queue; const Buffer* from; Buffer* to; };
        std::vector<Way> ways{{"staging -> VRAM, DMA queue", dma, &up, &vram}, {"VRAM -> staging, DMA queue", dma, &vram, &down},
                              {"staging -> VRAM, compute queue", 0, &up, &vram}};
        if (can_import) {
            ways.push_back({"imported -> VRAM, DMA queue", dma, &imported, &vram});
            ways.push_back({"VRAM -> imported, DMA queue", dma, &vram, &imported});
        }
        for (const Way& w : ways) {
            std::vector<Cmd> cmds = copy_cmds(d, w.queue, *w.from, *w.to, size);
            copy_run(d, w.queue, cmds);
            Stat s;
            for (int r = 0; r < g_reps; ++r) s.add(static_cast<double>(size * cmds.size()) / copy_run(d, w.queue, cmds) * 1e-9);
            std::printf("%6llu KiB  %-32s %s\n", size >> 10, w.name, s.str().c_str());
        }
        // End to end from ordinary memory, with the CPU memcpy into staging.
        Transfers t = must(Transfers::create(d, 4, std::max<uint64_t>(size, 4ull << 20)), "Transfers");
        const uint64_t count = std::clamp<uint64_t>(kHost / size, 1, 512);
        Stat s, r;
        for (int k = 0; k < g_reps; ++k) {
            auto t0 = Clock::now();
            for (uint64_t i = 0; i < count; ++i) must(t.upload(vram, i * size, static_cast<char*>(host.p) + i * size, size), "upload");
            must(d.wait(must(t.flush(), "flush")), "wait");
            s.add(static_cast<double>(size * count) / since(t0) * 1e-9);
            t0 = Clock::now();
            for (uint64_t i = 0; i < std::min<uint64_t>(count, 64); ++i) must(t.download(static_cast<char*>(host.p) + i * size, vram, i * size, size), "download");
            r.add(static_cast<double>(size * std::min<uint64_t>(count, 64)) / since(t0) * 1e-9);
        }
        std::printf("%6llu KiB  %-32s %s\n%6llu KiB  %-32s %s\n", size >> 10, "Transfers::upload with memcpy", s.str().c_str(), size >> 10,
                    "Transfers::download, blocking", r.str().c_str());
    }
}

// ---- VRAM bandwidth --------------------------------------------------------------------------

struct VramSet {
    std::vector<Buffer> parts;
    Buffer sum;
    Pipeline pipe;
    static constexpr uint64_t kPart = 1ull << 30, kChunk = 128ull << 20;

    VramSet(Device& d, uint64_t bytes) {
        pipe = must(d.pipeline({spirv_vram_read, 16, {}, 64, "vram_read"}), "pipeline");
        sum = must(d.buffer(4096, Memory::Device, "sum"), "sum");
        for (uint64_t b = 0; b < bytes; b += kPart) parts.push_back(must(d.buffer(std::min(kPart, bytes - b), Memory::Device, "vram set"), "vram set"));
        for (Buffer& p : parts) {
            Cmd c = recorded(d, 0, [&](Cmd& k) { k.fill(p, 0, p.size(), 3); });
            must(d.wait(must(d.submit(0, c), "submit")), "wait");
        }
    }
    // Reads the whole set `rounds` times; returns the bytes read.
    uint64_t record(Cmd& c, int rounds) {
        uint64_t total = 0;
        for (int r = 0; r < rounds; ++r)
            for (Buffer& p : parts)
                for (uint64_t o = 0; o < p.size(); o += kChunk) {
                    const uint64_t n = std::min(kChunk, p.size() - o), push[2] = {p.address() + o, sum.address()};
                    c.dispatch(pipe, push, 16, static_cast<uint32_t>(n >> 16));
                    c.barrier();
                    total += n;
                }
        return total;
    }
};

void bench_vram(Device& d) {
    std::printf("\n== VRAM read by a compute shader: GB/s ==\n");
    for (uint64_t mb : {8ull, 24ull, 64ull, 256ull, 1024ull, 6144ull}) {
        VramSet set(d, mb << 20);
        const int rounds = static_cast<int>(std::max<uint64_t>(1, 6144 / mb));
        Transfers t = must(Transfers::create(d, 1, 4096), "Transfers");
        Stat s;
        for (int r = 0; r <= g_reps; ++r) {
            uint64_t bytes = 0;
            Cmd c = recorded(d, 0, [&](Cmd& k) {
                k.fill(set.sum, 0, 4096, 0);
                k.barrier();
                k.timestamp(0);
                bytes = set.record(k, rounds);
                k.timestamp(1);
            });
            const Ticket done = must(d.submit(0, c), "submit");
            must(d.wait(done), "wait");
            uint32_t got = 0;
            must(t.download(&got, set.sum, 0, 4), "download");
            if (got != static_cast<uint32_t>(bytes / 4 * 3)) { std::printf("FATAL wrong checksum\n"); std::exit(1); }
            if (r) s.add(static_cast<double>(bytes) / must(c.seconds(0, 1), "time") * 1e-9);
        }
        std::printf("working set %5llu MiB: %s%s\n", mb, s.str("%.1f").c_str(), mb <= 24 ? "   (fits in the GPU caches)" : "");
    }
}

void bench_busy(Device& d) {
    std::printf("\n== transfers while the compute queue reads VRAM without pause ==\n");
    VramSet set(d, 2ull << 30);
    Buffer vram = must(d.buffer(kHost, Memory::Device, "vram"), "vram");
    Buffer up = must(d.buffer(kHost, Memory::Upload, "up"), "up"), down = must(d.buffer(kHost, Memory::Readback, "down"), "down");
    uint64_t bytes = 0;
    auto load = [&](Cmd& c) { c.timestamp(0); bytes = set.record(c, 12); c.timestamp(1); };
    Stat alone;
    for (int r = 0; r < g_reps; ++r) {
        Cmd c = recorded(d, 0, load);
        must(d.wait(must(d.submit(0, c), "submit")), "wait");
        alone.add(static_cast<double>(bytes) / must(c.seconds(0, 1), "time") * 1e-9);
    }
    std::printf("compute alone: %s GB/s of VRAM reads\n", alone.str("%.1f").c_str());
    for (uint64_t size : {64ull << 10, 1ull << 20, 6ull << 20, 64ull << 20})
        for (int dir = 0; dir < 2; ++dir) {
            std::vector<Cmd> cmds = dir ? copy_cmds(d, d.transfer_queue(), vram, down, size) : copy_cmds(d, d.transfer_queue(), up, vram, size);
            Stat s, w;
            int overrun = 0;
            for (int r = 0; r < g_reps; ++r) {
                Cmd a = recorded(d, 0, load), b = recorded(d, 0, load);
                must(d.submit(0, a), "submit");
                const Ticket last = must(d.submit(0, b), "submit");
                Sleep(3);   // let the load start
                double sec = 0;
                uint64_t moved = 0;
                // Copies cover most of the first load so that its slowdown is visible.
                const auto t0 = Clock::now();
                while (since(t0) < 0.10) { sec += copy_run(d, d.transfer_queue(), cmds); moved += size * cmds.size(); }
                if (d.done(last)) ++overrun;
                s.add(static_cast<double>(moved) / sec * 1e-9);
                must(d.wait(last), "wait");
                w.add(static_cast<double>(bytes) / must(a.seconds(0, 1), "time") * 1e-9);
            }
            std::printf("%6llu KiB %-9s %s GB/s; compute reads during it %s GB/s%s\n", size >> 10, dir ? "download" : "upload", s.str().c_str(), w.str("%.1f").c_str(),
                        overrun ? "  (WARNING: load ended before the copies)" : "");
        }
}

// ---- latency ---------------------------------------------------------------------------------

void bench_latency(Device& d) {
    std::printf("\n== submit to completion seen by the CPU: microseconds, p50 / p95 / p99 / min / max ==\n");
    Pipeline spin = must(d.pipeline({spirv_spin, 12, {}, 64, "spin"}), "spin");
    Buffer out = must(d.buffer(4096, Memory::Device, "out"), "out");
    struct { uint64_t dst; uint32_t rounds; } p{out.address(), 0};
    const int n = g_quick ? 300 : 3000;
    for (int mode = 0; mode < 3; ++mode) {
        const uint32_t q = mode == 2 ? d.transfer_queue() : 0;
        Cmd c = recorded(d, q, [&](Cmd& k) {
            if (mode == 2) k.fill(out, 0, 64, 1); else k.dispatch(spin, &p, 12, 1);
        });
        Stat s;
        for (int i = 0; i < n; ++i) {
            const auto t0 = Clock::now();
            const Ticket t = must(d.submit(q, c), "submit");
            if (mode == 1) while (!d.done(t)) _mm_pause();
            else must(d.wait(t), "wait");
            s.add(since(t0) * 1e6);
        }
        const char* names[] = {"1-group dispatch, vkWaitSemaphores", "1-group dispatch, busy polling", "64-byte fill on the DMA queue, vkWaitSemaphores"};
        std::printf("%-50s %.1f / %.1f / %.1f / %.1f / %.1f\n", names[mode], s.at(.5), s.at(.95), s.at(.99), s.at(0), s.at(1));
    }
    // Dependent dispatches inside one command buffer.
    Stat s;
    for (int i = 0; i < 50; ++i) {
        Cmd c = recorded(d, 0, [&](Cmd& k) {
            k.timestamp(0);
            for (int j = 0; j < 1000; ++j) { k.dispatch(spin, &p, 12, 1); k.barrier(); }
            k.timestamp(1);
        });
        must(d.wait(must(d.submit(0, c), "submit")), "wait");
        s.add(must(c.seconds(0, 1), "time") * 1e6 / 1000);
    }
    std::printf("dispatch + barrier inside a command buffer: %s us\n", s.str().c_str());
}

// The driver moves the shader clock by itself, by a factor of about 2 between runs. The probe is
// a fixed chain of integer operations timed next to each measurement: its rate (million rounds
// per second) is proportional to the clock, so two results compare only at the same rate.
struct ClockProbe {
    Pipeline spin;
    Buffer out;
    static constexpr uint32_t kRounds = 20000;
    Stat rate;
    explicit ClockProbe(Device& d) : spin(must(d.pipeline({spirv_spin, 12, {}, 64, "spin"}), "spin")), out(must(d.buffer(4096, Memory::Device, "out"), "out")) {}
    void record(Cmd& c) {   // timestamps 62 and 63
        struct { uint64_t dst; uint32_t rounds; } p{out.address(), kRounds};
        c.barrier();
        c.timestamp(62);
        c.dispatch(spin, &p, 12, 1);
        c.barrier();
        c.timestamp(63);
    }
    void read(const Cmd& c) { rate.add(kRounds * 1e-6 / must(c.seconds(62, 63), "probe")); }
    double take() { const double r = rate.at(0.5); rate.v.clear(); return r; }
};

// How the driver sets the clock when short pieces of work are separated by idle time, as in the engine,
// and whether light work on another queue keeps it high.
void bench_clock(Device& d) {
    std::printf("\n== clock: probe rate (Mrounds/s) p10 / p50 / p90, over 3 s of 0.3 ms loads ==\n");
    ClockProbe probe(d);
    Pipeline spin = must(d.pipeline({spirv_spin, 12, {}, 64, "spin"}), "spin");
    Buffer out = must(d.buffer(4096, Memory::Device, "out"), "out");
    std::vector<Cmd> cmds, keep;
    for (int i = 0; i < 4; ++i) cmds.push_back(must(d.cmd(0), "cmd")), keep.push_back(must(d.cmd(1), "cmd"));
    for (const uint32_t groups : {0u, 1u, 64u})
        for (const double gap : {0.0, 0.2, 0.5, 1.0, 2.0, 5.0}) {
            Stat s;
            Ticket busy[4] = {};
            uint32_t k = 0;
            const auto t0 = Clock::now();
            for (uint32_t i = 0; since(t0) < 3; ++i) {
                if (groups)                                     // two pieces of about 0.5 ms always queued
                    while (!busy[k % 4].value || d.done(busy[k % 4])) {
                        if (k >= 2 && busy[(k + 2) % 4].value && !d.done(busy[(k + 2) % 4])) break;
                        Cmd& c = keep[k % 4];
                        struct { uint64_t dst; uint32_t rounds; } p{out.address(), 100000};
                        must(c.begin(), "begin");
                        c.dispatch(spin, &p, 12, groups);
                        must(c.end(), "end");
                        busy[k % 4] = must(d.submit(1, c), "submit");
                        ++k;
                    }
                Cmd& c = cmds[i % 4];
                must(c.begin(), "begin");
                struct { uint64_t dst; uint32_t rounds; } p{out.address(), 20000};
                c.dispatch(spin, &p, 12, 512);
                probe.record(c);
                must(c.end(), "end");
                must(d.wait(must(d.submit(0, c), "submit")), "wait");
                if (since(t0) > 0.5) s.add(ClockProbe::kRounds * 1e-6 / must(c.seconds(62, 63), "probe"));
                const auto g0 = Clock::now();
                while (since(g0) * 1e3 < gap) _mm_pause();
            }
            for (const Ticket t : busy) if (t.value) must(d.wait(t), "wait");
            std::printf("other queue %2u groups, idle %.1f ms: %.0f / %.0f / %.0f\n", groups, gap, s.at(.1), s.at(.5), s.at(.9));
        }
}

// ---- kernels ---------------------------------------------------------------------------------

// Many distinct matrices, so that weights always come from VRAM and not from the GPU caches.
struct MatrixPool {
    Buffer buf;
    uint64_t stride = 0;
    uint32_t count = 0;
    MatrixPool() = default;
    MatrixPool(Device& d, Transfers& t, WType type, uint32_t rows, uint32_t cols, uint64_t bytes) {
        stride = wtype_row_bytes(type, cols) * rows;
        count = static_cast<uint32_t>(bytes / stride);
        buf = must(d.buffer(stride * count, Memory::Device, "matrices"), "matrices");
        Rng r(9);
        const uint32_t distinct = 8;
        std::vector<uint8_t> w(stride * distinct);
        random_weights(type, w.data(), w.size(), r);
        for (uint32_t i = 0; i < count; i += distinct)
            must(t.upload(buf, i * stride, w.data(), stride * std::min(distinct, count - i)), "upload");
        must(d.wait(must(t.flush(), "flush")), "wait");
    }
    uint64_t at(uint32_t i) const { return buf.address() + (i % count) * stride; }
};

struct KernelBench {
    Device& d;
    Kernels& k;
    Transfers& t;
    Buffer x, rec, y, jobs;
    ClockProbe probe;
    static constexpr uint32_t kJobs = 48;

    KernelBench(Device& dev, Kernels& ker, Transfers& tr) : d(dev), k(ker), t(tr), probe(dev) {
        Rng r(4);
        std::vector<float> h(5120 * kMaxBatch);
        for (auto& v : h) v = r.normal();
        x = must(d.buffer(h.size() * 4, Memory::Device, "x"), "x");
        must(t.upload(x, 0, h.data(), h.size() * 4), "upload");
        must(d.wait(must(t.flush(), "flush")), "wait");
        rec = must(d.buffer(act_bytes(Act::F32, 5120, kMaxBatch), Memory::Device, "records"), "records");
        y = must(d.buffer(uint64_t{kJobs} * kMaxBatch * 5120 * 4, Memory::Device, "y"), "y");
        jobs = must(d.buffer(4096 * sizeof(GpuJob), Memory::DeviceMapped, "jobs"), "jobs");
    }

    // Microseconds per matrix with `per` matrices per dispatch and a barrier after each dispatch.
    Stat run(const MatrixPool& pool, const MatvecKind& kind, uint32_t rows, uint32_t cols, uint32_t per) {
        // Each sample goes once through the pool, or 200 dispatches.
        const uint32_t total = std::min({pool.count / per * per, 200 * per, 4096u / per * per});
        std::vector<GpuJob> j;
        for (uint32_t i = 0; i < total; ++i)
            j.push_back(matvec_job(kind.type, pool.at(i), rows, cols, rec.address(), kind.batch, y.address() + uint64_t{i % per} * kMaxBatch * 5120 * 4));
        std::memcpy(jobs.mapped(), j.data(), j.size() * sizeof(GpuJob));
        Stat s;
        for (int r = 0; r <= g_reps; ++r) {
            Cmd c = recorded(d, 0, [&](Cmd& q) {
                must(k.record_act(q, kind.act, x.address(), 5120, cols, kind.batch, rec.address()), "act");
                q.barrier();
                q.timestamp(0);
                for (uint32_t i = 0; i < total; i += per) {
                    must(k.record_matvec(q, kind, jobs.address() + i * sizeof(GpuJob), per, rows), "matvec");
                    q.barrier();
                }
                q.timestamp(1);
                probe.record(q);
            });
            must(d.wait(must(d.submit(0, c), "submit")), "wait");
            if (r) { s.add(must(c.seconds(0, 1), "time") * 1e6 / total); probe.read(c); }
        }
        return s;
    }
};

void bench_kernels(Device& d, Kernels& k) {
    Transfers t = must(Transfers::create(d), "Transfers");
    KernelBench b(d, k, t);
    std::printf("\n== matrix times B vectors: GPU microseconds per matrix, weights cycling through 1.5 GiB of VRAM ==\n");
    std::printf("%-8s %-10s %-9s %s  %-3s %-26s %-6s %s\n", "type", "shape", "act", "sg", "B", "48 per dispatch", "GB/s", "clock probe");
    for (WType w : {WType::Q1_0, WType::IQ1_S, WType::Q5_K, WType::Q8_0, WType::IQ1_M, WType::IQ2_XXS, WType::IQ2_XS, WType::BF16}) {
        const bool main = w == WType::Q1_0 || w == WType::IQ1_S;
        for (int down = 0; down < 2; ++down) {
            if (down && !main) continue;
            const uint32_t cols = down ? 2304 : 5120, rows = down ? 5120 : 2304;
            const MatrixPool pool(d, t, w, rows, cols, 1536ull << 20);
            auto line = [&](Act a, uint32_t batch, uint32_t sg, bool compact) {
                const MatvecKind kind{w, a, batch, sg, compact};
                Stat s = b.run(pool, kind, rows, cols, 48);
                std::printf("%-8s %ux%u  %-9s %u  %u   %-26s %-6.0f %.0f\n", wtype_name(w), cols, rows, (std::string(act_name(a)) + (compact ? "+4K" : "")).c_str(), sg, batch,
                            s.str().c_str(), static_cast<double>(pool.stride) * 1e-3 / s.at(0.5), b.probe.take());
            };
            for (uint32_t batch : {1u, 2u, 4u, 8u}) {
                if ((!main || g_quick) && batch == 2) continue;
                if (w == WType::BF16) { line(Act::F32, batch, 64, false); line(Act::F32, batch, 32, false); continue; }
                line(Act::I8, batch, 64, false);
                line(Act::I8, batch, 32, false);
                if (w == WType::IQ1_S) line(Act::I8, batch, 64, true);
                if (w == WType::Q1_0) line(Act::I8Planar, batch, 64, false);
                if (main) line(Act::F16, batch, 64, false);
                if (main) line(Act::F16, batch, 32, false);
                line(Act::F32, batch, 64, false);
            }
            if (main)
                for (uint32_t per : {1u, 6u, 24u})
                    for (uint32_t sg : {64u, 32u}) {
                        Stat s = b.run(pool, {w, Act::I8, 1, sg, false}, rows, cols, per);
                        std::printf("%-8s %ux%u  i8 sg %u B 1, only %2u per dispatch: %s us per matrix, clock probe %.0f\n", wtype_name(w), cols, rows, sg, per, s.str().c_str(), b.probe.take());
                    }
        }
    }
}

// ---- experts ---------------------------------------------------------------------------------

void bench_expert(Device& d, Kernels& k) {
    Transfers t = must(Transfers::create(d), "Transfers");
    std::printf("\n== full experts, 5120 -> 2304 -> 5120: activation, gate+up, down, weighted sum ==\n");
    constexpr uint32_t n = 5120, f = 2304;
    auto run = must(ExpertRunner::create(k, {n, f, 48, 48}), "ExpertRunner");
    ClockProbe probe(d);
    Rng r(8);
    std::vector<float> h(uint64_t{n} * kMaxBatch);
    for (auto& v : h) v = r.normal();
    Buffer x = must(d.buffer(h.size() * 4, Memory::Device, "x"), "x"), out = must(d.buffer(h.size() * 4, Memory::Device, "out"), "out");
    must(t.upload(x, 0, h.data(), h.size() * 4), "upload");
    must(d.wait(must(t.flush(), "flush")), "wait");
    struct Case { const char* name; uint32_t npos, experts, share; };   // share: positions per expert
    const Case cases[] = {{"1 position, 6 experts", 1, 6, 1}, {"4 positions, 24 distinct experts", 4, 24, 1}, {"4 positions, 12 experts used twice", 4, 12, 2},
                          {"4 positions, 6 experts shared by all", 4, 6, 4}, {"8 positions, 48 distinct experts", 8, 48, 1}, {"8 positions, 6 experts shared by all", 8, 6, 8}};
    for (WType w : {WType::Q1_0, WType::IQ1_S}) {
        const MatrixPool in(d, t, w, f, n, 2000ull << 20), dn(d, t, w, n, f, 1000ull << 20);
        for (Act a : {Act::I8, Act::F16, Act::F32})
            for (const Case& cs : cases) {
                Stat gpu, wall, rec;
                uint32_t cursor = 0;
                Cmd c = must(d.cmd(0), "cmd");   // reused: a new one costs several hundred microseconds
                for (int i = 0; i < 12 * g_reps + 3; ++i) {
                    std::vector<ExpertUse> uses(cs.experts);
                    for (uint32_t e = 0; e < cs.experts; ++e) {
                        ExpertUse& u = uses[e];
                        u.gate = in.at(cursor * 2); u.up = in.at(cursor * 2 + 1); u.down = dn.at(cursor);
                        ++cursor;
                        u.count = cs.share;
                        for (uint32_t v = 0; v < cs.share; ++v) { u.pos[v] = static_cast<uint8_t>((e * cs.share + v) % cs.npos); u.weight[v] = 0.2f; }
                    }
                    const auto t0 = Clock::now();
                    must(c.begin(), "begin");
                    c.timestamp(0);
                    must(run->record(c, w, w, w, a, uses, x.address(), cs.npos, out.address(), false), "record");
                    c.timestamp(1);
                    probe.record(c);
                    must(c.end(), "end");
                    const double tr = since(t0);
                    must(d.wait(must(d.submit(0, c), "submit")), "wait");
                    if (i < 3) continue;   // pipeline compilation
                    wall.add(since(t0) * 1e6);
                    rec.add(tr * 1e6);
                    gpu.add(must(c.seconds(0, 1), "time") * 1e6);
                    probe.read(c);
                }
                std::printf("%-6s %-4s %-38s GPU %7.1f us (p5 %.1f, p95 %.1f) | record %.1f us, wall %.1f us (with the probe) | clock probe %.0f\n", wtype_name(w), act_name(a), cs.name, gpu.at(.5), gpu.at(.05),
                            gpu.at(.95), rec.at(.5), wall.at(.5), probe.take());
            }
    }
}

int isa(const Args& a) {
    DeviceOptions o;
    o.pipeline_stats = true;
    auto d = must(Device::create(o), "device");
    auto k = must(Kernels::create(*d), "kernels");
    if (a.rest.size() < 5) { std::printf("usage: vk_bench isa TYPE ACT BATCH SUBGROUP [COMPACT]\n"); return 1; }
    MatvecKind kind;
    kind.type = static_cast<WType>(std::stoul(a.rest[1]));
    kind.act = static_cast<Act>(std::stoul(a.rest[2]));
    kind.batch = std::stoul(a.rest[3]);
    kind.subgroup = std::stoul(a.rest[4]);
    kind.compact_grid = a.rest.size() > 5 && a.rest[5] == "1";
    const Pipeline* p = must(k->matvec_pipeline(kind), "pipeline");
    std::printf("%s", d->pipeline_report(*p, true).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a(argc, argv);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (a.has("isa")) return isa(a);
    g_quick = a.has("--quick");
    if (const std::string r = a.value("--reps"); !r.empty()) g_reps = std::max(1, std::stoi(r));
    else if (g_quick) g_reps = 3;
    const bool all = !(a.has("transfer") || a.has("busy") || a.has("latency") || a.has("clock") || a.has("vram") || a.has("kernels") || a.has("expert"));
    auto d = must(Device::create(device_options(a)), "Device::create");
    std::printf("%s, %s, %d repetitions\n", d->info().name.c_str(), d->info().driver.c_str(), g_reps);
    if (all || a.has("transfer")) bench_transfer(*d);
    if (all || a.has("busy")) bench_busy(*d);
    if (all || a.has("latency")) bench_latency(*d);
    if (all || a.has("clock")) bench_clock(*d);
    if (all || a.has("vram")) bench_vram(*d);
    if (all || a.has("kernels") || a.has("expert")) {
        auto k = must(Kernels::create(*d), "Kernels::create");
        if (all || a.has("kernels")) bench_kernels(*d, *k);
        if (all || a.has("expert")) bench_expert(*d, *k);
    }
    return finish(*d, a);
}
