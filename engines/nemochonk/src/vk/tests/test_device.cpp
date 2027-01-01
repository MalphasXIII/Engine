// Device layer: limits, budget, transfers, tickets, errors.
#include <algorithm>
#include <windows.h>

#include <chrono>

#include "shaders_embedded.h"
#include "util.h"
#include "vk/transfer.h"

using namespace vkt;

namespace {

std::vector<uint8_t> random_bytes(size_t n, uint64_t seed) {
    Rng r(seed);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(r.bits());
    return v;
}

void test_info(Device& d) {
    const DeviceInfo& i = d.info();
    std::printf("%s | %s | VRAM %llu MiB, CPU-visible %llu MiB | max buffer %llu MiB, allocation %llu MiB\n", i.name.c_str(), i.driver.c_str(),
                i.vram_bytes >> 20, i.vram_mapped_bytes >> 20, i.max_buffer >> 20, i.max_allocation >> 20);
    std::printf("subgroups %u..%u, dot8 accelerated %d, dedicated transfer %d, host import %d (align %llu), compute queues used %u\n", i.min_subgroup,
                i.max_subgroup, i.dot8_accelerated, i.dedicated_transfer, i.host_import, i.host_import_alignment, i.compute_queues);
    for (const auto& n : i.notes) std::printf("note: %s\n", n.c_str());
    CHECK(i.vram_bytes > (8ull << 30));
    CHECK(!d.lost());
}

void test_budget(Device& d) {
    const MemoryBudget before = d.budget();
    std::printf("VRAM budget %llu MiB, usage %llu MiB\n", before.budget >> 20, before.usage >> 20);
    {
        Buffer b = must(d.buffer(100 << 20, Memory::Device, "b"), "100 MiB");
        CHECK(d.budget().ours >= before.ours + (100 << 20));
        CHECK(b.address() != 0 && b.mapped() == nullptr);
    }
    CHECK(d.budget().ours == before.ours);
    auto big = d.buffer(d.info().max_buffer + 4096, Memory::Device, "too big");
    CHECK(!big.ok() && big.status().err == Err::InvalidArgument);
    CHECK(d.buffer(0, Memory::Device).status().err == Err::InvalidArgument);
}

void test_cap(const DeviceOptions& base) {
    DeviceOptions o = base;
    o.vram_cap = 64 << 20;
    auto d = must(Device::create(o), "second device");
    Buffer a = must(d->buffer(48 << 20, Memory::Device, "a"), "48 MiB");
    auto b = d->buffer(32 << 20, Memory::Device, "b");
    CHECK(!b.ok() && b.status().err == Err::BudgetExceeded);
    std::printf("cap message: %s\n", b.status().msg.c_str());
    a.reset();
    CHECK(d->buffer(32 << 20, Memory::Device, "b").ok());
}

// A real driver out-of-memory: the 256 MiB CPU-visible heap is small enough to exhaust safely.
void test_oom(Device& d) {
    std::vector<Buffer> all;
    Err e = Err::Ok;
    while (all.size() < 16) {
        auto b = d.buffer(32 << 20, Memory::DeviceMapped, "mapped");
        if (!b.ok()) { e = b.status().err; break; }
        all.push_back(std::move(*b));
    }
    std::printf("CPU-visible VRAM: %zu x 32 MiB allocated, then %s\n", all.size(), err_name(e));
    if (e != Err::Ok) CHECK(e == Err::OutOfDeviceMemory);
    all.clear();
    CHECK(!d.lost());
    CHECK(d.buffer(1 << 20, Memory::DeviceMapped).ok());
}

void test_transfers(Device& d) {
    Transfers t = must(Transfers::create(d, 3, 1 << 20), "Transfers");
    const auto src = random_bytes((5 << 20) + 12345, 1);
    Buffer v = must(d.buffer(8 << 20, Memory::Device, "v"), "v");
    Rng r(2);
    std::vector<uint8_t> model(8 << 20);
    // One big upload, then many small ones, flushed at random points.
    must(t.upload(v, 0, model.data(), model.size()), "upload");
    must(t.flush().status(), "flush");
    for (int i = 0; i < 200; ++i) {
        const uint64_t n = 4 * (1 + r.bits() % (i % 20 == 0 ? 1200000 : 3000)), so = r.bits() % (src.size() - n), off = 4 * (r.bits() % ((model.size() - n) / 4));
        // Copies of one slot are unordered, so overlapping writes need a flush and a wait between them.
        must(t.upload(v, off, src.data() + so, n), "upload");
        std::memcpy(model.data() + off, src.data() + so, n);
        must(d.wait(must(t.flush(), "flush")), "wait");
    }
    std::vector<uint8_t> back(model.size());
    must(t.download(back.data(), v, 0, back.size()), "download");
    CHECK(back == model);
    std::vector<uint8_t> part(1000);
    must(t.download(part.data(), v, 4096, part.size()), "download");
    CHECK(!std::memcmp(part.data(), model.data() + 4096, part.size()));
    CHECK(t.upload(v, v.size() - 4, src.data(), 8).err == Err::InvalidArgument);
    CHECK(t.download(part.data(), v, v.size(), 8).err == Err::InvalidArgument);
}

void test_import(Device& d) {
    if (!d.info().host_import) { std::printf("host import not available: skipped\n"); return; }
    const size_t n = 4 << 20;
    void* p = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    CHECK(d.import_host(static_cast<char*>(p) + 8, n - 4096).status().err == Err::InvalidArgument);
    {
        const auto src = random_bytes(n, 3);
        std::memcpy(p, src.data(), n);
        Buffer h = must(d.import_host(p, n), "import_host");
        Buffer v = must(d.buffer(n, Memory::Device, "v"), "v");
        Transfers t = must(Transfers::create(d, 2, 1 << 20), "Transfers");
        must(t.copy(h, 0, v, 0, n), "copy");
        const Ticket k = must(t.flush(), "flush");
        std::vector<uint8_t> back(n);
        must(t.download(back.data(), v, 0, n, k), "download");
        CHECK(back == src);
    }
    VirtualFree(p, 0, MEM_RELEASE);
}

struct SpinPush { uint64_t dst; uint32_t rounds; };

// An interval must cover the dispatch between its two stamps even when other work comes first.
void test_timestamps(Device& d) {
    Pipeline spin = must(d.pipeline({spirv_spin, 12, {}, 64, "spin"}), "spin");
    Buffer out = must(d.buffer(4096, Memory::Device, "out"), "out");
    double lowest = 1e9;
    for (int i = 0; i < 40; ++i) {
        const SpinPush before{out.address(), 2000}, p{out.address(), 320000};
        Cmd c = must(d.cmd(0), "cmd");
        must(c.begin(), "begin");
        c.dispatch(spin, &before, 12, 1);
        c.barrier();
        c.timestamp(0);
        c.dispatch(spin, &p, 12, 512);
        c.timestamp(1);
        must(c.end(), "end");
        const auto t0 = std::chrono::steady_clock::now();
        must(d.wait(must(d.submit(0, c), "submit")), "wait");
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), gpu = must(c.seconds(0, 1), "timestamps");
        CHECK(gpu <= wall);
        lowest = std::min(lowest, gpu);
    }
    std::printf("timestamps: shortest of 40 equal dispatches %.1f ms\n", lowest * 1e3);
    CHECK(lowest > 4e-3);   // 13.6 ms or more were seen on this card
}

void test_queues(Device& d) {
    Pipeline spin = must(d.pipeline({spirv_spin, 12, {}, 64, "spin"}), "spin");
    Buffer out = must(d.buffer(4096, Memory::Device, "out"), "out");
    Cmd c = must(d.cmd(0), "cmd");
    must(c.begin(), "begin");
    c.timestamp(0);
    // Several short dispatches, about 100 ms in all.
    for (int i = 0; i < 20; ++i) {
        const SpinPush p{out.address(), 60000};
        c.dispatch(spin, &p, 12, 512);
        c.barrier();
    }
    c.timestamp(1);
    must(c.end(), "end");
    CHECK(!c.seconds(0, 1).ok());   // not run yet
    const Ticket work = must(d.submit(0, c), "submit");
    const Status early = d.wait(work, 0);
    CHECK(early.err == Err::Timeout);
    // An upload on the DMA queue finishes while the compute queue is busy.
    Transfers t = must(Transfers::create(d, 2, 1 << 20), "Transfers");
    const auto src = random_bytes(4 << 20, 5);
    Buffer v = must(d.buffer(src.size(), Memory::Device, "v"), "v");
    must(t.upload(v, 0, src.data(), src.size()), "upload");
    const Ticket up = must(t.flush(), "flush");
    must(d.wait(up), "wait");
    std::printf("upload finished while compute was still running: %s\n", d.done(work) ? "no" : "yes");
    must(d.wait(work), "wait");
    CHECK(d.done(work));
    const double s = must(c.seconds(0, 1), "timestamps");
    std::printf("spin: %.1f ms on the GPU\n", s * 1e3);
    CHECK(s > 0 && s < 5);

    // Compute waits for an upload on the GPU timeline, on another queue: copy v -> w after it.
    Buffer w = must(d.buffer(src.size(), Memory::Device, "w"), "w");
    const uint32_t q = d.compute_queues() - 1;
    Cmd e = must(d.cmd(q), "cmd");
    must(e.begin(), "begin");
    e.copy(v, 0, w, 0, src.size());
    e.barrier();
    must(e.end(), "end");
    const auto src2 = random_bytes(src.size(), 6);
    must(t.upload(v, 0, src2.data(), src2.size()), "upload");
    const Ticket up2 = must(t.flush(), "flush");
    const Ticket cp = must(d.submit(q, e, {&up2, 1}), "submit");
    std::vector<uint8_t> back(src.size());
    must(t.download(back.data(), w, 0, back.size(), cp), "download");
    CHECK(back == src2);
    CHECK(d.submit(d.transfer_queue(), e).status().err == Err::InvalidArgument);
}

// Injected errors: we do not hang the GPU of a desktop to get real ones.
void test_errors(const DeviceOptions& base) {
    auto d = must(Device::create(base), "device");
    Buffer b = must(d->buffer(4096, Memory::Device), "b");
    Cmd c = must(d->cmd(0), "cmd");
    must(c.begin(), "begin");
    c.fill(b, 0, 4096, 7);
    must(c.end(), "end");
    d->inject_submit_error(Err::OutOfDeviceMemory);
    CHECK(d->submit(0, c).status().err == Err::OutOfDeviceMemory);
    CHECK(!d->lost());
    const Ticket t = must(d->submit(0, c), "submit after an OOM");
    must(d->wait(t), "wait");
    d->inject_submit_error(Err::DeviceLost);
    CHECK(d->submit(0, c).status().err == Err::DeviceLost);
    CHECK(d->lost());
    CHECK(d->submit(0, c).status().err == Err::DeviceLost);
    CHECK(d->buffer(4096, Memory::Device).status().err == Err::DeviceLost);
    CHECK(d->wait({0, 1000}).err == Err::DeviceLost);
    CHECK(d->done({0, 1000}));
    CHECK(d->budget().ours >= 4096);   // b is still alive
}

}  // namespace

int main(int argc, char** argv) {
    const Args a(argc, argv);
    const DeviceOptions o = device_options(a);
    auto d = must(Device::create(o), "Device::create");
    test_info(*d);
    test_budget(*d);
    test_cap(o);
    test_oom(*d);
    test_transfers(*d);
    test_import(*d);
    test_timestamps(*d);
    test_queues(*d);
    test_errors(o);
    CHECK(d->budget().ours == 0);
    return finish(*d, a);
}
