// usage: io_bench <dir> [GiB = 8] [repeats = 5]
// Creates its own temporary file in <dir> (never overwrites) and deletes it at the end.
#include "eng/io/io.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace eng::io;
static constexpr uint64_t MiB = 1 << 20;
static std::wstring g_path;  // set only once this process has created the file
static double now() { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return double(c.QuadPart) / double(f.QuadPart); }
[[noreturn]] static void die(const char* what, DWORD e = GetLastError()) {
    std::fprintf(stderr, "%s: error %lu\n", what, e);
    if (!g_path.empty()) DeleteFileW(g_path.c_str());
    std::fflush(nullptr);
    ExitProcess(1);
}
static BOOL WINAPI on_break(DWORD) { if (!g_path.empty()) DeleteFileW(g_path.c_str()); return FALSE; }

// Minimum, median and maximum over the repeats.
struct Spread {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    std::string str(const char* unit) {
        std::sort(v.begin(), v.end());
        char b[128];
        std::snprintf(b, sizeof b, "%8.2f [%8.2f .. %8.2f] %s", v[v.size() / 2], v.front(), v.back(), unit);
        return b;
    }
};
static double pct(std::vector<double>& v, double q) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; }
static std::byte* alloc(uint64_t n) {
    auto* p = static_cast<std::byte*>(VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!p) die("VirtualAlloc");
    std::memset(p, 1, n);  // no page faults inside the measurements
    return p;
}

// Reference without the module: plain overlapped reads of 2 MiB, constant depth 4.
static double raw(uint64_t size, std::byte* buf, double secs, uint64_t seed) {
    HANDLE h = CreateFileW(g_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("open");
    HANDLE port = CreateIoCompletionPort(h, nullptr, 0, 1);
    if (!port) die("port");
    OVERLAPPED ov[4]; std::mt19937_64 g(seed); uint64_t bytes = 0; int n = 0;
    const DWORD bs = 2 * MiB; const double t0 = now();
    auto issue = [&](int i) {
        ov[i] = {}; const uint64_t o = g() % (size / bs) * bs; ov[i].Offset = DWORD(o); ov[i].OffsetHigh = DWORD(o >> 32);
        if (!ReadFile(h, buf + uint64_t(i) * bs, bs, nullptr, &ov[i]) && GetLastError() != ERROR_IO_PENDING) die("raw read");
        ++n;
    };
    for (int i = 0; i < 4; ++i) issue(i);
    while (n) {
        DWORD got; ULONG_PTR k; OVERLAPPED* o;
        if (!GetQueuedCompletionStatus(port, &got, &k, &o, INFINITE)) die("raw completion");
        --n; bytes += got;
        if (now() - t0 < secs) issue(int(o - ov));
    }
    const double mbps = double(bytes) / (now() - t0) / 1e6;
    CloseHandle(h); CloseHandle(port);
    return mbps;
}

// Same reference for the Engram pattern: bursts of 48 single-sector-envelope reads, all submitted at once.
static double raw_rows(uint64_t size, std::byte* buf, double secs, uint64_t seed) {
    HANDLE h = CreateFileW(g_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("open");
    HANDLE port = CreateIoCompletionPort(h, nullptr, 0, 1);
    if (!port) die("port");
    OVERLAPPED ov[48]; std::mt19937_64 g(seed); std::vector<double> v; const double t0 = now();
    do {
        const double t = now();
        for (int i = 0; i < 48; ++i) {
            ov[i] = {}; const uint64_t o = g() % (size / 4096) * 4096; ov[i].Offset = DWORD(o); ov[i].OffsetHigh = DWORD(o >> 32);
            if (!ReadFile(h, buf + i * 4096, 4096, nullptr, &ov[i]) && GetLastError() != ERROR_IO_PENDING) die("raw read");
        }
        for (int i = 0; i < 48; ++i) { DWORD got; ULONG_PTR k; OVERLAPPED* o; if (!GetQueuedCompletionStatus(port, &got, &k, &o, INFINITE)) die("raw completion"); }
        v.push_back(now() - t);
    } while (now() - t0 < secs);
    CloseHandle(h); CloseHandle(port);
    return pct(v, .5) * 1e3;
}

struct Bench {
    IoEngine& e; FileId f; uint64_t size; std::byte* pool; uint64_t pool_size; std::mt19937_64 g{11};
    static constexpr uint64_t kSlot = slot_size(uint64_t(3.4 * MiB));
    uint64_t slots() const { return pool_size / kSlot; }

    // 3 slices per expert, 1.6 to 3.4 MiB, all of one layer the same size, 32-byte aligned offsets.
    std::vector<ReadDesc> experts(int n, bool direct, uint64_t first_slot = 0) {
        std::vector<ReadDesc> d;
        const uint64_t bytes = align_down(uint64_t((1.6 + 1.8 * double(g() % 1000) / 1000) * MiB)) / 32 * 32;
        for (int i = 0; i < n * 3; ++i) {
            std::byte* slot = pool + (first_slot + uint64_t(i)) % slots() * kSlot;
            d.push_back({f, g() % ((size - bytes) / 32) * 32, bytes, slot, direct ? kSlot : bytes, direct ? Placement::may_shift : Placement::exact});
        }
        return d;
    }
    std::vector<ReadDesc> engram(std::byte* rows) {
        std::vector<ReadDesc> d;
        for (int i = 0; i < 48; ++i) d.push_back({f, g() % (size / 144) * 144, 144, rows + i * 144, 144});
        return d;
    }
    static void ok(const Group& x) { for (uint32_t i = 0; i < x.size(); ++i) if (x.result(i).error && x.result(i).error != ERROR_OPERATION_ABORTED) die("engine read", x.result(i).error); }

    // Steady stream of 2 MiB reads, same pattern as raw().
    double stream(double secs) {
        DiskLimits l; l.depth = 4; l.bytes = 64 * MiB; e.set_limits(f, l);
        std::vector<Group> q; uint64_t bytes = 0; size_t head = 0; const double t0 = now();
        auto push = [&](uint64_t slot) { q.push_back(e.submit(ReadDesc{f, g() % (size / (2 * MiB)) * 2 * MiB, 2 * MiB, pool + slot * 2 * MiB, 2 * MiB}, Priority::demand)); };
        for (uint64_t i = 0; i < 8; ++i) push(i);
        while (head < q.size()) {
            q[head].wait(); ok(q[head]); bytes += 2 * MiB;
            if (now() - t0 < secs) push(head % 8);
            ++head;
        }
        const double r = double(bytes) / (now() - t0) / 1e6;
        e.set_limits(f, DiskLimits{});
        return r;
    }
    struct Layers { double mbps, first_ms, all_p50, all_p99; };
    Layers layers(int n, bool direct, double secs) {
        std::vector<double> first, all; uint64_t bytes = 0; const double t0 = now();
        do {
            auto d = experts(n, direct);
            const double t = now(); uint32_t u;
            Group x = e.submit(d, Priority::demand, 3);
            x.next_unit(u); first.push_back(now() - t);
            x.wait(); all.push_back(now() - t);
            ok(x); bytes += d.size() * d[0].size;
        } while (now() - t0 < secs);
        const double dt = now() - t0;
        return {double(bytes) / dt / 1e6, pct(first, .5) * 1e3, pct(all, .5) * 1e3, pct(all, .99) * 1e3};
    }
    // Latency of a demand group, optionally while prefetches keep the disk busy.
    struct Lat { double p50, p99, prefetch_mbps, depth, device_p50_us; };
    Lat latency(bool rows, bool load, double secs) {
        static std::byte row_buf[48 * 144];
        std::vector<Group> bg; std::vector<double> v;
        const uint64_t half = slots() / 2;
        uint64_t batch = 0;
        e.reset_stats();
        const double t0 = now();
        do {
            if (load) {  // keep two batches of 7 experts queued, in distinct slots
                std::erase_if(bg, [&](const Group& x) { if (x.done()) ok(x); return x.done(); });
                while (bg.size() < 2) bg.push_back(e.submit(experts(7, true, half + (batch++ % 3) * 21), Priority::prefetch, 3));
            }
            const double t = now();
            Group x = e.submit(rows ? engram(row_buf) : experts(1, true), Priority::demand, rows ? 1 : 3);
            x.wait(); v.push_back(now() - t);
            ok(x);
            if (load) Sleep(rows ? 1 : 5);
        } while (now() - t0 < secs);
        const double dt = now() - t0;
        const auto s = e.stats();
        for (auto& x : bg) { e.cancel(x); x.wait(); ok(x); }
        return {pct(v, .5) * 1e3, pct(v, .99) * 1e3, double(s.disks[0].cls[1].payload_bytes) / dt / 1e6, s.disks[0].mean_in_flight, s.disks[0].device_latency.p50};
    }
};

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: io_bench <dir> [GiB = 8] [repeats = 5]\n"); return 2; }
    const uint64_t gib = argc > 2 ? uint64_t(std::clamp(_wtoi(argv[2]), 1, 8)) : 8;
    const int reps = argc > 3 ? std::max(1, _wtoi(argv[3])) : 5;
    const uint64_t size = gib << 30;
    ULARGE_INTEGER avail;
    if (!GetDiskFreeSpaceExW(argv[1], &avail, nullptr, nullptr)) die("directory");
    if (avail.QuadPart < size + (4ull << 30)) { std::fprintf(stderr, "not enough free space\n"); return 1; }
    SetConsoleCtrlHandler(on_break, TRUE);
    const std::wstring path = std::wstring(argv[1]) + L"\\io_bench_" + std::to_wstring(GetCurrentProcessId()) + L".tmp";
    HANDLE w = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (w == INVALID_HANDLE_VALUE) die("create");
    g_path = path;
    const uint64_t pool_size = 126 * Bench::kSlot;
    std::byte* pool = alloc(pool_size);
    std::mt19937_64 g(7);
    double t = now();
    for (uint64_t o = 0; o < size; o += 8 * MiB) {
        auto* q = reinterpret_cast<uint64_t*>(pool);
        for (size_t i = 0; i < 8 * MiB / 8; ++i) q[i] = g();
        DWORD n = 0;
        if (!WriteFile(w, pool, DWORD(8 * MiB), &n, nullptr) || n != 8 * MiB) { const DWORD err = GetLastError(); CloseHandle(w); die("write", err); }
    }
    CloseHandle(w);
    // From here on Windows deletes the file even if this process is killed.
    // NO_BUFFERING matters here: see "Buffered handles" in io.h.
    HANDLE guard = CreateFileW(path.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_NO_BUFFERING, nullptr);
    if (guard == INVALID_HANDLE_VALUE) die("guard");
    std::printf("%llu GiB of random data written in %.1f s; %d repeats; median [min .. max]\n", gib, now() - t, reps);
    {
        IoEngine e;
        const auto f = e.open_file(path);
        if (f.error) die("open_file", f.error);
        std::printf("disk: %s\n", e.stats().disks[0].name.c_str());
        Bench b{e, f.id, size, pool, pool_size};

        auto compare_rows = [&](const char* when) {
            Spread x, y;
            for (int i = 0; i < reps; ++i) { x.add(raw_rows(size, pool, 1, 200 + i)); y.add(b.latency(true, false, 1).p50); }
            std::printf("48 Engram rows, p50, %s\n  plain Win32           %s\n  eng_io                %s\n", when, x.str("ms").c_str(), y.str("ms").c_str());
        };
        compare_rows("before the expert load");
        Spread r, s;
        for (int i = 0; i < reps; ++i) { r.add(raw(size, pool, 2, 100 + i)); s.add(b.stream(2)); }
        std::printf("random 2 MiB, depth 4, plain Win32   %s\n", r.str("MB/s").c_str());
        std::printf("random 2 MiB, depth 4, eng_io        %s\n", s.str("MB/s").c_str());

        for (uint64_t mb : {8, 16, 32}) {
            DiskLimits l; l.bytes = mb * MiB; e.set_limits(f.id, l);
            Spread x; for (int i = 0; i < reps; ++i) x.add(b.layers(6, true, 1.5).mbps);
            std::printf("6 experts, %2llu MiB in flight          %s\n", mb, x.str("MB/s").c_str());
        }
        e.set_limits(f.id, DiskLimits{});

        for (int n : {1, 3, 6, 42}) for (bool direct : {true, false}) {
            if (!direct && n != 6) continue;
            Spread a, c, d, p;
            for (int i = 0; i < reps; ++i) { const auto x = b.layers(n, direct, 2); a.add(x.mbps); c.add(x.first_ms); d.add(x.all_p50); p.add(x.all_p99); }
            std::printf("layer of %2d experts, %s\n  throughput            %s\n  first expert ready    %s\n  whole layer, p50      %s\n  whole layer, p99      %s\n",
                        n, direct ? "direct" : "bounce buffers", a.str("MB/s").c_str(), c.str("ms").c_str(), d.str("ms").c_str(), p.str("ms").c_str());
        }
        compare_rows("after the expert load");
        for (bool rows : {true, false}) for (bool load : {false, true}) {
            Spread a, c, d, q, v;
            for (int i = 0; i < reps; ++i) { const auto x = b.latency(rows, load, 2); a.add(x.p50); c.add(x.p99); d.add(x.prefetch_mbps); q.add(x.depth); v.add(x.device_p50_us); }
            std::printf("%s, %s\n  p50                   %s\n  p99                   %s\n", rows ? "Engram, 48 rows of 144 bytes" : "1 demand expert (3 slices)",
                        load ? "while experts are prefetched" : "idle disk", a.str("ms").c_str(), c.str("ms").c_str());
            std::printf("  mean depth when busy  %s\n  device read, p50      %s\n", q.str("").c_str(), v.str("us").c_str());
            if (load) std::printf("  prefetch meanwhile    %s\n", d.str("MB/s").c_str());
        }
    }
    CloseHandle(guard);
    if (GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES) { DeleteFileW(path.c_str()); }
    const bool gone = GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES;
    std::printf("temporary file %s\n", gone ? "deleted" : "NOT DELETED");
    return gone ? 0 : 1;
}
