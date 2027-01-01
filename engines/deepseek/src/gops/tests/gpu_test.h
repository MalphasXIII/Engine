// Shared by the GPU tests of the step modules: a scratch buffer, one-shot runs, comparison with a reference.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>

#include "util.h"

namespace vkt {
using Floats = std::vector<float>;

struct Gpu {
    Device& dev;
    Buffer mem, up, down;
    Cmd cmd;
    uint64_t used = 0;
    static constexpr uint64_t kBytes = 512ull << 20;
    explicit Gpu(Device& d) : dev(d) {
        mem = must(d.buffer(kBytes, Memory::Device), "vram");
        up = must(d.buffer(kBytes, Memory::Upload), "upload");
        down = must(d.buffer(64ull << 20, Memory::Readback), "readback");
        cmd = must(d.cmd(0), "cmd");
    }
    void reset() { used = 0; }
    uint64_t space(uint64_t bytes) {
        const uint64_t at = used;
        used += (bytes + 255) / 256 * 256 + 256;
        if (used > kBytes) { std::printf("test memory full\n"); std::exit(1); }
        return at;
    }
    uint64_t addr(uint64_t at) const { return mem.address() + at; }
    template <class T>
    uint64_t put(const std::vector<T>& v) {
        const uint64_t at = space(v.size() * sizeof(T));
        std::memcpy(static_cast<char*>(up.mapped()) + at, v.data(), v.size() * sizeof(T));
        puts.push_back({at, v.size() * sizeof(T)});
        return at;
    }
    std::vector<std::pair<uint64_t, uint64_t>> puts;
    // Uploads what was put, fills guards around `out`, runs, returns the output. Seconds in `time`.
    Floats run(const std::function<Status(Cmd&)>& f, uint64_t out, std::size_t count) {
        must(cmd.begin(), "begin");
        for (auto [at, n] : puts) cmd.copy(up, at, mem, at, n);
        puts.clear();
        const uint64_t bytes = count * 4;
        cmd.fill(mem, out + bytes, 4, 0x7f123456);
        cmd.timestamp(0);
        must(f(cmd), "record");
        cmd.timestamp(1);
        cmd.copy(mem, out, down, 0, bytes + 4);
        cmd.barrier();
        must(cmd.end(), "end");
        must(dev.wait(must(dev.submit(0, cmd), "submit")), "wait");
        time = must(cmd.seconds(0, 1), "time");
        Floats r(count + 1);
        std::memcpy(r.data(), down.mapped(), bytes + 4);
        uint32_t guard;
        std::memcpy(&guard, &r[count], 4);
        CHECK(guard == 0x7f123456);
        r.resize(count);
        return r;
    }
    double time = 0;
};

struct Diff {
    double rel = 0, max = 0;
};
inline Diff compare(const float* a, const float* r, std::size_t n) {
    double d = 0, s = 0, m = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(a[i]) - r[i];
        d += e * e, s += static_cast<double>(r[i]) * r[i], m = std::max(m, std::fabs(e));
    }
    if (s == 0) return {std::sqrt(d), m};
    return {std::sqrt(d / s), m / std::sqrt(s / static_cast<double>(n))};
}
inline void check(const char* what, const Floats& a, const Floats& r, uint32_t rows, double rel, double max) {
    CHECK(a.size() == r.size());
    const std::size_t w = r.size() / rows;
    Diff worst;
    for (uint32_t i = 0; i < rows; ++i) {
        const Diff e = compare(&a[i * w], &r[i * w], w);
        worst.rel = std::max(worst.rel, e.rel), worst.max = std::max(worst.max, e.max);
    }
    static std::map<std::string, Diff> all;
    Diff& t = all[what];
    if (worst.rel > t.rel || worst.max > t.max) {
        t.rel = std::max(t.rel, worst.rel), t.max = std::max(t.max, worst.max);
        if (t.rel > rel || t.max > max) {
            std::printf("FAIL %s: relative %.2e (limit %.0e), max %.2e (limit %.0e)\n", what, t.rel, rel, t.max, max);
            ++g_failures;
        }
    }
}

inline Floats gauss(Rng& r, std::size_t n, float s = 1) {
    Floats v(n);
    for (float& x : v) x = r.normal() * s;
    return v;
}

}  // namespace vkt
