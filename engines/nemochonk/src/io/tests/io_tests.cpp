// usage: io_tests <case> [second directory]
// Files are created under the user temp directory (and the second directory) and deleted on exit.
#include "eng/io/io.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>

using namespace eng::io;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static std::vector<fs::path> g_dirs;
static void cleanup() { std::error_code e; for (auto& d : g_dirs) fs::remove_all(d, e); g_dirs.clear(); }
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); cleanup(); std::fflush(stderr); std::_Exit(1); } } while (0)

// Known contents: byte at offset o is byte (o % 8) of mix(o / 8).
static uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
}
static bool matches(const std::byte* p, uint64_t off, uint64_t n) {
    uint64_t i = 0;
    auto one = [&](uint64_t o) { return uint8_t(mix(o / 8) >> (8 * (o % 8))); };
    for (; i < n && (off + i) % 8; ++i) if (uint8_t(p[i]) != one(off + i)) return false;
    for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, p + i, 8); if (v != mix((off + i) / 8)) return false; }
    for (; i < n; ++i) if (uint8_t(p[i]) != one(off + i)) return false;
    return true;
}
static fs::path make_dir(const fs::path& parent) {
    fs::path d = parent / ("eng_io_test_" + std::to_string(GetCurrentProcessId()));
    CHECK(fs::create_directory(d));
    g_dirs.push_back(d);
    return d;
}
static fs::path temp_dir() { static fs::path d = make_dir(fs::temp_directory_path()); return d; }
static fs::path make_file(const fs::path& dir, const char* name, uint64_t size) {
    fs::path p = dir / name;
    HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, 0, nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    std::vector<uint64_t> b((4u << 20) / 8);
    for (uint64_t o = 0; o < size;) {
        for (size_t i = 0; i < b.size(); ++i) b[i] = mix(o / 8 + i);
        DWORD want = DWORD(std::min<uint64_t>(size - o, b.size() * 8)), got = 0;
        CHECK(WriteFile(h, b.data(), want, &got, nullptr) && got == want);
        o += want;
    }
    CloseHandle(h);
    return p;
}

struct Buffer {
    std::byte* p; uint64_t n;
    explicit Buffer(uint64_t size) : p(static_cast<std::byte*>(VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE))), n(size) { CHECK(p); }
    Buffer(Buffer&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
    ~Buffer() { if (p) VirtualFree(p, 0, MEM_RELEASE); }
    void fill(uint8_t v = 0xA5) { std::memset(p, v, n); }
    bool is(uint64_t from, uint64_t to, uint8_t v = 0xA5) const { return std::all_of(p + from, p + to, [&](std::byte b) { return b == std::byte(v); }); }
};

// Holds device reads inside the fault hook and records the order in which they were issued.
struct Gate {
    std::mutex mu; std::condition_variable cv;
    bool open = false;
    std::vector<uint64_t> order;
    FaultHook hook() {
        return [this](const FaultPoint& p) {
            std::unique_lock l(mu);
            order.push_back(p.offset);
            cv.notify_all();
            cv.wait(l, [&] { return open; });
            return Fault{};
        };
    }
    void wait_issued(size_t n) { std::unique_lock l(mu); CHECK(cv.wait_for(l, std::chrono::seconds(20), [&] { return order.size() >= n; })); }
    void release() { std::lock_guard l(mu); open = true; cv.notify_all(); }
};
static Config gated(Gate& g) {
    Config c;
    c.workers = 1; c.limits.depth = 1;
    c.fault_hook = g.hook();
    return c;
}
static constexpr uint64_t K = 4096, M = 1 << 20;

static void run_data(uint32_t max_transfer, int rounds, uint64_t file_size) {
    const auto path = make_file(temp_dir(), "data.bin", file_size);
    Config c; c.max_transfer = max_transfer;
    IoEngine e(c);
    const auto f = e.open_file(path);
    CHECK(!f.error && f.size == file_size);
    std::mt19937_64 g(1);
    constexpr int N = 24;
    std::vector<Buffer> bufs;
    for (int i = 0; i < N; ++i) bufs.emplace_back(4 * M + 4 * K);
    uint64_t direct = 0, bounced = 0, bytes = 0, reads = 0, at_eof = 0;
    for (int r = 0; r < rounds; ++r) {
        std::vector<ReadDesc> d;
        std::vector<uint64_t> start;
        for (int i = 0; i < N; ++i) {
            bufs[i].fill();
            const uint64_t cap = g() % 3 ? 4 * M : 16 * K;
            const uint64_t size = 1 + g() % cap;
            uint64_t off = g() % (file_size - size + 1);
            if (g() % 8 == 0) { off = file_size - size; ++at_eof; }
            if (g() % 4 == 0) off = align_down(off);
            const uint64_t shift = g() % 3 == 0 ? 1 + g() % (K - 1) : 0;
            const bool tight = g() % 4 == 0;  // no room for the envelope
            start.push_back(shift);
            d.push_back({f.id, off, size, bufs[i].p + shift, tight ? size : bufs[i].n - shift, g() % 3 ? Placement::may_shift : Placement::exact, false});
        }
        Group grp = e.submit(d, Priority(g() % 3));
        CHECK(grp.wait(60000));
        for (int i = 0; i < N; ++i) {
            const Result& q = grp.result(i);
            const Buffer& b = bufs[i];
            if (!q.ok() || q.joined) std::fprintf(stderr, "read %d: error %u joined %d offset %llu size %llu\n", i, q.error, q.joined, d[i].offset, d[i].size);
            CHECK(q.ok() && q.size == d[i].size && !q.joined);
            CHECK(matches(q.payload, d[i].offset, d[i].size));
            if (d[i].placement == Placement::exact) CHECK(q.payload == d[i].dst);
            if (q.direct) {
                CHECK(q.payload == b.p + d[i].offset % K);
                CHECK(b.is(envelope_size(d[i].offset, d[i].size), b.n));
                ++direct;
            } else {
                CHECK(q.payload == d[i].dst);
                CHECK(b.is(0, start[i]) && b.is(start[i] + d[i].size, b.n));
                ++bounced;
            }
            const bool can = start[i] == 0 && d[i].dst_capacity >= envelope_size(d[i].offset, d[i].size) &&
                             (d[i].placement == Placement::may_shift || d[i].offset % K == 0);
            CHECK(q.direct == can);
            ++reads; bytes += d[i].size;
        }
    }
    CHECK(direct && bounced && at_eof);
    const Stats s = e.stats();
    CHECK(s.disks.size() == 1 && s.disks[0].direct == direct && s.disks[0].bounced == bounced);
    std::printf("%llu reads, %.1f MB, %llu direct, %llu bounced, %llu ending at EOF, max_transfer %u, %llu device reads\n", reads, double(bytes) / 1e6, direct, bounced, at_eof, max_transfer, s.disks[0].device_reads);
}
static void t_data() { run_data(4u << 20, 120, 256 * M + 12345); }
static void t_chunked() { run_data(64u << 10, 40, 64 * M + 777); }

static ReadDesc rd(FileId f, uint64_t off, uint64_t n, Buffer& b, uint64_t at = 0) { return {f, off, n, b.p + at, b.n - at}; }

static void t_priority() {
    const auto path = make_file(temp_dir(), "p.bin", 4 * M);
    Gate gate; IoEngine e(gated(gate));
    const FileId f = e.open_file(path).id;
    Buffer b(64 * 2 * K);
    Group first = e.submit(rd(f, 0, K, b), Priority::background);
    gate.wait_issued(1);
    std::vector<Group> gs;
    const Priority cls[] = {Priority::background, Priority::prefetch, Priority::demand};
    uint64_t n = 1;
    for (Priority p : cls) for (int i = 0; i < 3; ++i, ++n) gs.push_back(e.submit(rd(f, n * 64 * K, K, b, n * 2 * K), p));
    CHECK(e.stats().disks[0].queued == 9);
    gate.release();
    for (auto& g : gs) CHECK(g.wait(20000) && g.result(0).ok());
    const std::vector<uint64_t> want{0, 7, 8, 9, 4, 5, 6, 1, 2, 3};
    CHECK(gate.order.size() == want.size());
    for (size_t i = 0; i < want.size(); ++i) CHECK(gate.order[i] == want[i] * 64 * K);

    // A demand read also overtakes the rest of a large split read.
    Gate g2; Config c = gated(g2); c.max_transfer = 64 * K;  // 256 KiB
    IoEngine e2(c);
    const FileId f2 = e2.open_file(path).id;
    Buffer big(M);
    Group bulk = e2.submit(rd(f2, 0, M, big), Priority::background);
    g2.wait_issued(1);
    Group dem = e2.submit(rd(f2, 2 * M, K, b), Priority::demand);
    g2.release();
    CHECK(dem.wait(20000) && bulk.wait(20000));
    CHECK(g2.order.size() == 5 && g2.order[1] == 2 * M && matches(big.p, 0, M));
}

static void t_promotion() {
    const auto path = make_file(temp_dir(), "p.bin", 4 * M);
    Gate gate; IoEngine e(gated(gate));
    const FileId f = e.open_file(path).id;
    Buffer b(64 * K);
    Group hold = e.submit(rd(f, 0, K, b), Priority::demand);
    gate.wait_issued(1);
    std::vector<Group> g;
    for (uint64_t i = 1; i <= 6; ++i) g.push_back(e.submit(rd(f, i * M / 2, K, b, i * 2 * K), i <= 4 ? Priority::prefetch : Priority::demand));
    CHECK(e.set_priority(g[2], Priority::demand) == 1);        // read 3: behind the demands 5 and 6
    CHECK(e.set_priority(g[5], 0, Priority::background));      // read 6: last
    CHECK(e.set_priority(g[3], 0, Priority::prefetch));        // read 4: unchanged
    gate.release();
    for (auto& x : g) CHECK(x.wait(20000) && x.result(0).ok());
    const std::vector<uint64_t> want{0, 5, 3, 1, 2, 4, 6};
    for (size_t i = 0; i < want.size(); ++i) CHECK(gate.order[i] == want[i] * M / 2);
    CHECK(!e.set_priority(g[0], 0, Priority::demand));         // finished
    const auto s = e.stats().disks[0];
    CHECK(s.cls[0].completed == 3 && s.cls[1].completed == 3 && s.cls[2].completed == 1);
}

static void t_join() {
    const auto path = make_file(temp_dir(), "j.bin", 8 * M);
    {   // Joining a read in flight and a queued one.
        Gate gate; IoEngine e(gated(gate));
        const FileId f = e.open_file(path).id;
        Buffer a(2 * M), b(2 * M), c(2 * M), d(2 * M), x(2 * M);
        const uint64_t off = M + 32, n = M + 100;
        Group g1 = e.submit(rd(f, off, n, a), Priority::prefetch);
        gate.wait_issued(1);
        Group same = e.submit(rd(f, off, n, b), Priority::demand);
        Group part = e.submit(rd(f, off + 5000, 7777, c, 13), Priority::demand);
        Group shared = e.submit(rd(f, off, n, a), Priority::demand);
        ReadDesc nj = rd(f, off, n, d); nj.allow_join = false;
        Group separate = e.submit(nj, Priority::background);
        Group wider = e.submit(rd(f, off, n + 1, x), Priority::background);
        // Queued prefetch raised by a demand that joins it.
        Buffer q1(64 * K), q2(64 * K), q3(64 * K);
        Group p1 = e.submit(rd(f, 4 * M, K, q1), Priority::prefetch);
        Group p2 = e.submit(rd(f, 5 * M, K, q2), Priority::prefetch);
        Group p3 = e.submit(rd(f, 5 * M, K, q3), Priority::demand);
        gate.release();
        for (Group* g : {&g1, &same, &part, &shared, &separate, &wider, &p1, &p2, &p3}) CHECK(g->wait(20000) && g->result(0).ok());
        CHECK(!g1.result(0).joined && same.result(0).joined && part.result(0).joined && shared.result(0).joined && p3.result(0).joined);
        CHECK(!separate.result(0).joined && !wider.result(0).joined);
        CHECK(matches(g1.result(0).payload, off, n) && matches(same.result(0).payload, off, n) && matches(part.result(0).payload, off + 5000, 7777));
        CHECK(shared.result(0).payload == g1.result(0).payload);
        CHECK(matches(separate.result(0).payload, off, n) && matches(wider.result(0).payload, off, n + 1) && matches(q3.p, 5 * M, K));
        CHECK(gate.order.size() == 5 && gate.order[1] == 5 * M && gate.order[2] == 4 * M);
        CHECK(e.stats().disks[0].joined == 4);
    }
    {   // The owner is cancelled while others still want the data.
        Gate gate; IoEngine e(gated(gate));
        const FileId f = e.open_file(path).id;
        Buffer a(2 * M), b(2 * M), c(2 * M), d(2 * M);
        Group g1 = e.submit(rd(f, 40, M, a), Priority::prefetch);
        gate.wait_issued(1);
        Group g2 = e.submit(rd(f, 40, M, b), Priority::demand);
        CHECK(e.cancel(g1, 0));
        CHECK(!g1.done());                                      // the device may still write to a
        Group q1 = e.submit(rd(f, 3 * M, M, c), Priority::prefetch);
        Group q2 = e.submit(rd(f, 3 * M + 8, 5000, d), Priority::prefetch);
        Group q3 = e.submit(rd(f, 3 * M + 16, 100, d, 16 * K), Priority::prefetch);
        CHECK(e.cancel(q1, 0) && q1.done());                    // queued: finished at once
        gate.release();
        CHECK(g1.wait(20000) && g2.wait(20000) && q2.wait(20000) && q3.wait(20000));
        CHECK(g1.result(0).error == ERROR_OPERATION_ABORTED && q1.result(0).error == ERROR_OPERATION_ABORTED);
        CHECK(g2.result(0).ok() && matches(g2.result(0).payload, 40, M));
        CHECK(q2.result(0).ok() && !q2.result(0).joined && matches(q2.result(0).payload, 3 * M + 8, 5000));
        CHECK(q3.result(0).ok() && q3.result(0).joined && matches(q3.result(0).payload, 3 * M + 16, 100));
        CHECK(gate.order.size() == 2);
    }
}

static void t_cancel() {
    const auto path = make_file(temp_dir(), "c.bin", 64 * M);
    Gate gate; Config c = gated(gate); c.max_transfer = 64 * K;  // 256 KiB
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    Buffer a(2 * M), b(2 * M);
    b.fill();
    Group run = e.submit(rd(f, 0, M, a), Priority::demand);
    gate.wait_issued(1);
    Group queued = e.submit(rd(f, 2 * M, M, b), Priority::demand);
    CHECK(e.cancel(queued) == 1 && queued.done() && queued.result(0).error == ERROR_OPERATION_ABORTED);
    CHECK(!e.cancel(queued, 0));                                // already finished
    CHECK(e.cancel(run, 0) && !e.cancel(run, 0) && !run.done());
    gate.release();
    CHECK(run.wait(20000) && run.result(0).error == ERROR_OPERATION_ABORTED);
    CHECK(gate.order.size() == 1);                              // the other pieces were dropped
    CHECK(b.is(0, b.n));
    Group after = e.submit(rd(f, 7, M, a), Priority::demand);
    CHECK(after.wait(20000) && after.result(0).ok() && matches(after.result(0).payload, 7, M));
    CHECK(!e.cancel(after, 0));
    const auto s = e.stats().disks[0];
    CHECK(s.cls[0].cancelled == 2 && s.cls[0].completed == 1);
}

static void t_cancel_storm() {
    // Real device cancellation: a finished read must never touch its buffer again.
    const auto path = make_file(temp_dir(), "s.bin", 256 * M);
    IoEngine e;
    const FileId f = e.open_file(path).id;
    std::mt19937_64 g(5);
    std::vector<Buffer> bufs;
    for (int i = 0; i < 32; ++i) bufs.emplace_back(slot_size(3 * M));
    uint64_t cancelled = 0, completed = 0;
    for (int r = 0; r < 60; ++r) {
        std::vector<ReadDesc> d;
        for (auto& b : bufs) { const uint64_t n = 1 + g() % (3 * M); d.push_back(rd(f, g() % (256 * M - n), n, b)); if (g() % 4 == 0) d.back().dst_capacity = n; }
        Group grp = e.submit(d, Priority::demand);
        const uint64_t after = g() % 32;
        uint32_t u;
        for (uint64_t i = 0; i < after; ++i) CHECK(grp.next_unit(u, 20000) == Next::unit);
        std::vector<char> want(32);
        for (uint32_t i = 0; i < 32; ++i) if (g() % 3) want[i] = e.cancel(grp, i);
        CHECK(grp.wait(20000));
        for (uint32_t i = 0; i < 32; ++i) {
            const Result& q = grp.result(i);
            CHECK(q.error == (want[i] ? uint32_t(ERROR_OPERATION_ABORTED) : 0u));
            if (q.ok()) { CHECK(matches(q.payload, d[i].offset, d[i].size)); ++completed; } else { bufs[i].fill(0x3C); ++cancelled; }
        }
        if (r % 10 == 0) Sleep(20);
        for (uint32_t i = 0; i < 32; ++i) if (want[i]) CHECK(bufs[i].is(0, bufs[i].n, 0x3C));
    }
    CHECK(cancelled > 100 && completed > 100);
    std::printf("%llu cancelled, %llu completed\n", cancelled, completed);
}

static void t_faults() {
    const uint64_t size = 8 * M + 100;
    const auto path = make_file(temp_dir(), "f.bin", size);
    Config c; c.max_transfer = 64 * K;  // 256 KiB
    c.fault_hook = [](const FaultPoint& p) {
        Fault x;
        if (p.offset == 1 * M) x.error = ERROR_IO_DEVICE;
        if (p.offset == 2 * M + 64 * K) x.error = ERROR_CRC;   // second piece of a split read
        if (p.offset == 3 * M) x.max_bytes = 512;               // short read
        if (p.offset == 4 * M) x.max_bytes = 512;               // short, but the payload arrived
        return x;
    };
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    const auto missing = e.open_file(temp_dir() / "missing.bin");
    CHECK(missing.error == ERROR_FILE_NOT_FOUND);
    Buffer b(16 * M);
    const ReadDesc d[] = {
        rd(f, 1 * M + 5, 100, b, 0),                 // 0 device error
        rd(f, 2 * M, M, b, 1 * M),                   // 1 CRC in one piece
        rd(f, 3 * M, 5000, b, 2 * M + 4 * K),        // 2 short read
        rd(f, 4 * M + 10, 500, b, 3 * M),            // 3 fine
        rd(missing.id, 0, 10, b, 4 * M),             // 4 missing file
        rd(f, size - 5, 6, b, 5 * M),                // 5 past the end
        rd(f, UINT64_MAX - 2, 10, b, 5 * M),         // 6 overflow
        {f, 0, 100, b.p + 6 * M, 99},                // 7 buffer too small
        {f, 0, 100, nullptr, 100},                   // 8 no buffer
        {FileId(77), 0, 100, b.p + 7 * M, 100},      // 9 unknown file
        rd(f, 5, 0, b, 8 * M),                       // 10 empty read
        rd(f, 5 * M + 3, 2 * M, b, 9 * M),           // 11 fine
    };
    Group g = e.submit(d, Priority::demand);
    CHECK(g.wait(20000));
    const uint32_t want[] = {ERROR_IO_DEVICE, ERROR_CRC, ERROR_HANDLE_EOF, 0, ERROR_FILE_NOT_FOUND, ERROR_HANDLE_EOF, ERROR_HANDLE_EOF,
                             ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, ERROR_INVALID_HANDLE, 0, 0};
    for (uint32_t i = 0; i < std::size(want); ++i) {
        if (g.result(i).error != want[i]) std::fprintf(stderr, "read %u: error %u, expected %u\n", i, g.result(i).error, want[i]);
        CHECK(g.result(i).error == want[i]);
        if (want[i]) CHECK(g.result(i).payload == nullptr);
        else CHECK(matches(g.result(i).payload, d[i].offset, d[i].size));
    }
    CHECK(e.stats().disks[0].cls[0].failed == 3 && e.stats().rejected == 6);
    // An error reported by Windows itself, not by the hook: the destination is not writable.
    DWORD old;
    Buffer ro(64 * K);
    CHECK(VirtualProtect(ro.p, ro.n, PAGE_READONLY, &old));
    Group g2 = e.submit(rd(f, 0, 4 * K, ro), Priority::demand);
    CHECK(g2.wait(20000) && g2.result(0).error == ERROR_NOACCESS);
    // The queue still works after all of this.
    Group g3 = e.submit(rd(f, 6 * M + 1, M, b), Priority::demand);
    CHECK(g3.wait(20000) && g3.result(0).ok() && matches(g3.result(0).payload, 6 * M + 1, M));
}

static void t_quota() {
    const auto path = make_file(temp_dir(), "q.bin", 4 * M);
    Gate gate; Config c = gated(gate); c.max_pending = 4;
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    Buffer b(64 * K);
    std::vector<ReadDesc> d;
    for (uint64_t i = 0; i < 6; ++i) d.push_back(rd(f, i * 64 * K, K, b, i * 2 * K));
    Group g = e.submit(d, Priority::demand);
    CHECK(g.done(4) && g.done(5) && g.result(4).error == ERROR_NOT_ENOUGH_QUOTA && g.result(5).error == ERROR_NOT_ENOUGH_QUOTA);
    gate.release();
    CHECK(g.wait(20000));
    for (uint32_t i = 0; i < 4; ++i) CHECK(g.result(i).ok());
    Group h = e.submit(std::span(d).first(4), Priority::demand);
    CHECK(h.wait(20000) && h.result(3).ok());
}

static void t_units() {
    const auto path = make_file(temp_dir(), "u.bin", 64 * M);
    std::mutex mu; std::condition_variable cv; bool open = false;
    Config c; c.workers = 2;
    // Unit 0 has one slow slice, unit 2 one failing slice.
    c.fault_hook = [&](const FaultPoint& p) {
        Fault x;
        if (p.offset == 1 * M) { std::unique_lock l(mu); cv.wait(l, [&] { return open; }); }
        if (p.offset == 7 * M) x.error = ERROR_IO_DEVICE;
        return x;
    };
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    Buffer b(32 * M);
    std::vector<ReadDesc> d;
    for (uint64_t i = 0; i < 9; ++i) d.push_back(rd(f, i * M + 32, 900000, b, i * 2 * M));
    Group g = e.submit(d, Priority::demand, 3);
    CHECK(g.units() == 3 && g.size() == 9);
    uint32_t u1 = 9, u2 = 9, u3 = 9;
    CHECK(g.next_unit(u1, 20000) == Next::unit && g.next_unit(u2, 20000) == Next::unit);
    CHECK(u1 + u2 == 3 && u1 != u2 && u1 && u2);                // 1 and 2, in either order
    CHECK(g.unit_error(1) == 0 && g.unit_error(2) == ERROR_IO_DEVICE);
    for (uint32_t i = 3; i < 6; ++i) CHECK(matches(g.result(i).payload, d[i].offset, d[i].size));
    CHECK(g.next_unit(u3, 0) == Next::timeout && g.next_unit(u3, 30) == Next::timeout && !g.done() && !g.wait(10));
    CHECK(g.wait(0u, 20000) && g.wait(2u, 20000) && !g.done(1));  // members one by one
    { std::lock_guard l(mu); open = true; cv.notify_all(); }
    CHECK(g.next_unit(u3, 20000) == Next::unit && u3 == 0 && g.done());
    CHECK(g.next_unit(u3, 0) == Next::drained && g.next_unit(u3) == Next::drained);
    Group empty = e.submit(std::span<const ReadDesc>{}, Priority::demand);
    CHECK(empty.done() && empty.wait() && empty.next_unit(u3) == Next::drained);
}

static void t_shutdown() {
    const auto path = make_file(temp_dir(), "x.bin", 256 * M);
    uint64_t done = 0, aborted = 0; double worst = 0;
    for (int r = 0; r < 20; ++r) {
        std::vector<Buffer> bufs;
        for (int i = 0; i < 64; ++i) bufs.emplace_back(slot_size(3 * M));
        std::vector<Group> gs;
        {
            auto e = std::make_unique<IoEngine>();
            const FileId f = e->open_file(path).id;
            std::mt19937_64 g(r);
            for (int k = 0; k < 3; ++k) {
                std::vector<ReadDesc> d;
                for (int i = k; i < 64; i += 3) d.push_back(rd(f, g() % (200 * M), 1 + g() % (3 * M), bufs[i]));
                gs.push_back(e->submit(d, Priority(k)));
            }
            if (r % 2) { uint32_t u; CHECK(gs[0].next_unit(u, 20000) == Next::unit); }
            const auto t = Clock::now();
            e.reset();
            worst = std::max(worst, std::chrono::duration<double, std::milli>(Clock::now() - t).count());
        }
        for (auto& g : gs) {                                    // groups outlive the engine
            CHECK(g.done());
            for (uint32_t i = 0; i < g.size(); ++i) {
                const Result& q = g.result(i);
                CHECK(q.ok() || q.error == ERROR_OPERATION_ABORTED);
                ++(q.ok() ? done : aborted);
            }
        }
    }
    CHECK(aborted > 0);
    // Submissions racing with shutdown() are either served, aborted or refused, never lost.
    IoEngine e;
    const FileId f = e.open_file(path).id;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> refused{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 3; ++t) th.emplace_back([&, t] {
        Buffer b(slot_size(M)); std::mt19937_64 g(t);
        while (!stop) {
            Group x = e.submit(rd(f, g() % (200 * M), M, b), Priority::demand);
            CHECK(x.wait(20000));
            const uint32_t err = x.result(0).error;
            CHECK(!err || err == ERROR_OPERATION_ABORTED || err == ERROR_SHUTDOWN_IN_PROGRESS);
            if (err == ERROR_SHUTDOWN_IN_PROGRESS) ++refused;
        }
    });
    Sleep(100);
    e.shutdown(); e.shutdown();
    Sleep(20);
    stop = true;
    for (auto& t : th) t.join();
    CHECK(refused > 0 && e.open_file(path).error == ERROR_SHUTDOWN_IN_PROGRESS);
    std::printf("%llu completed, %llu aborted, slowest destruction %.2f ms\n", done, aborted, worst);
}

static void t_close_file() {
    const auto p1 = make_file(temp_dir(), "1.bin", 64 * M), p2 = make_file(temp_dir(), "2.bin", 64 * M);
    IoEngine e;
    const FileId f1 = e.open_file(p1).id, f2 = e.open_file(p2).id;
    std::vector<Buffer> bufs;
    std::vector<ReadDesc> d;
    for (uint64_t i = 0; i < 40; ++i) { bufs.emplace_back(slot_size(M)); d.push_back(rd(i % 2 ? f1 : f2, i * M + 9, M, bufs.back())); }
    Group g = e.submit(d, Priority::prefetch);
    e.close_file(f1); e.close_file(f1);
    for (uint32_t i = 1; i < 40; i += 2) CHECK(g.done(i) && (g.result(i).ok() || g.result(i).error == ERROR_OPERATION_ABORTED));
    CHECK(g.wait(20000));
    for (uint32_t i = 0; i < 40; i += 2) CHECK(g.result(i).ok() && matches(g.result(i).payload, d[i].offset, M));
    Group late = e.submit(d[1], Priority::demand);
    CHECK(late.wait(0u) && late.result(0).error == ERROR_INVALID_HANDLE);
    CHECK(fs::remove(p1));                                      // the handle is really closed
}

static void t_stress() {
    const uint64_t size = 128 * M;
    const auto path = make_file(temp_dir(), "z.bin", size);
    Config c; c.max_transfer = 512 * K; c.large_bounce_buffers = 2;
    std::atomic<uint64_t> calls{0};
    c.fault_hook = [&](const FaultPoint&) { Fault x; if (calls++ % 97 == 0) x.error = ERROR_IO_DEVICE; return x; };
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    std::atomic<uint64_t> ok{0}, cancelled{0}, failed{0}, joined{0};
    std::vector<std::thread> th;
    const auto end = Clock::now() + std::chrono::seconds(8);
    for (int t = 0; t < 4; ++t) th.emplace_back([&, t] {
        std::mt19937_64 g(100 + t);
        std::vector<Buffer> bufs;
        for (int i = 0; i < 12; ++i) bufs.emplace_back(slot_size(2 * M));
        while (Clock::now() < end) {
            std::vector<ReadDesc> d;
            for (auto& b : bufs) {
                const uint64_t n = 1 + g() % (g() % 2 ? 2 * M : 9000);
                // Few distinct offsets, so that threads often join each other.
                uint64_t off = g() % 2 ? (g() % 16) * M + 32 : g() % (size - n);
                d.push_back(rd(f, off, n, b));
                if (g() % 3 == 0) d.back().dst_capacity = n;
            }
            Group x = e.submit(d, Priority(g() % 3), 3);
            for (int k = 0; k < 6; ++k) {
                const uint32_t i = uint32_t(g() % 12);
                switch (g() % 3) {
                case 0: e.cancel(x, i); break;
                case 1: e.set_priority(x, i, Priority(g() % 3)); break;
                default: { uint32_t u; x.next_unit(u, 1); }
                }
            }
            CHECK(x.wait(60000));
            for (uint32_t i = 0; i < 12; ++i) {
                const Result& q = x.result(i);
                if (q.ok()) { CHECK(matches(q.payload, d[i].offset, d[i].size)); ++ok; joined += q.joined; }
                else if (q.error == ERROR_OPERATION_ABORTED) ++cancelled;
                else { CHECK(q.error == ERROR_IO_DEVICE); ++failed; }
            }
        }
    });
    for (auto& t : th) t.join();
    const auto s = e.stats().disks[0];
    CHECK(s.queued == 0 && s.in_flight == 0);
    uint64_t a = 0, b = 0, x = 0;
    for (auto& k : s.cls) { a += k.completed; b += k.cancelled; x += k.failed; }
    CHECK(a == ok && b == cancelled && x == failed && ok && cancelled && failed && joined);
    std::printf("%llu ok (%llu joined), %llu cancelled, %llu failed\n", ok.load(), joined.load(), cancelled.load(), failed.load());
}

static void t_stats() {
    const auto path = make_file(temp_dir(), "t.bin", 16 * M);
    Config c; c.workers = 1;
    c.fault_hook = [](const FaultPoint&) { Sleep(20); return Fault{}; };
    IoEngine e(c);
    const FileId f = e.open_file(path).id;
    Buffer b(8 * M);
    Group g = e.submit(rd(f, 100, 1000, b), Priority::demand);
    CHECK(g.wait(20000));
    auto s = e.stats();
    CHECK(s.disks[0].device_reads == 1 && s.disks[0].device_bytes == 4096 && s.disks[0].cls[0].payload_bytes == 1000);
    CHECK(s.disks[0].cls[0].latency.p50 >= 20000 && s.disks[0].cls[0].latency.p50 < 2e6);
    CHECK(s.demand_wait_seconds >= 0.020 && s.disks[0].demand_wait_seconds >= 0.020 && s.disks[0].max_in_flight == 1);
    CHECK(s.disks[0].busy_seconds >= 0.020 && s.disks[0].mean_in_flight > 0.99 && s.disks[0].mean_in_flight < 1.01);
    e.reset_stats();
    Sleep(30);
    s = e.stats();
    CHECK(s.demand_wait_seconds == 0 && s.disks[0].device_reads == 0 && s.disks[0].cls[0].latency.count == 0);
    Group p = e.submit(rd(f, 100, 1000, b), Priority::prefetch);
    CHECK(p.wait(20000) && e.stats().demand_wait_seconds == 0);  // prefetches are not a wait
}

static void t_two_disks(const fs::path& other) {
    const auto p1 = make_file(temp_dir(), "a.bin", 64 * M), p2 = make_file(make_dir(other), "b.bin", 64 * M);
    // Reads of file 1 are held; file 2 must progress when it is on another disk.
    std::mutex mu; std::condition_variable cv; bool open = false;
    Config c; c.limits.depth = 1; c.limits.low_depth = 1;
    c.fault_hook = [&](const FaultPoint& p) { if (p.file == 0) { std::unique_lock l(mu); cv.wait(l, [&] { return open; }); } return Fault{}; };
    IoEngine e(c);
    const auto f1 = e.open_file(p1), f2 = e.open_file(p2);
    CHECK(!f1.error && !f2.error && f1.id == 0);
    const auto s = e.stats();
    for (auto& d : s.disks) std::printf("%s\n", d.name.c_str());
    if (s.disks.size() < 2) { std::printf("both directories are on the same disk: separation NOT tested\n"); return; }
    std::vector<Buffer> bufs;
    std::vector<ReadDesc> d;
    for (uint64_t i = 0; i < 20; ++i) { bufs.emplace_back(slot_size(2 * M)); d.push_back(rd(i % 2 ? f2.id : f1.id, i * M + 5, 2 * M, bufs.back())); }
    Group g = e.submit(d, Priority::demand);
    for (uint32_t i = 1; i < 20; i += 2) CHECK(g.wait(i, 20000) && g.result(i).ok());
    for (uint32_t i = 0; i < 20; i += 2) CHECK(!g.done(i));
    { std::lock_guard l(mu); open = true; cv.notify_all(); }
    CHECK(g.wait(20000));
    for (uint32_t i = 0; i < 20; ++i) CHECK(g.result(i).ok() && matches(g.result(i).payload, d[i].offset, d[i].size));
}

int main(int argc, char** argv) {
    const std::string t = argc > 1 ? argv[1] : "";
    const auto start = Clock::now();
    if (t == "data") t_data(); else if (t == "chunked") t_chunked(); else if (t == "priority") t_priority();
    else if (t == "promotion") t_promotion(); else if (t == "join") t_join(); else if (t == "cancel") t_cancel();
    else if (t == "cancel_storm") t_cancel_storm(); else if (t == "faults") t_faults(); else if (t == "quota") t_quota();
    else if (t == "units") t_units(); else if (t == "shutdown") t_shutdown(); else if (t == "close_file") t_close_file();
    else if (t == "stress") t_stress(); else if (t == "stats") t_stats();
    else if (t == "two_disks" && argc > 2) t_two_disks(argv[2]);
    else { std::fprintf(stderr, "unknown case '%s'\n", t.c_str()); return 2; }
    cleanup();
    std::printf("%s passed in %.2f s\n", t.c_str(), std::chrono::duration<double>(Clock::now() - start).count());
}
