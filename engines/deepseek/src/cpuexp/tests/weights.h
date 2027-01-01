// Random weight matrices that end exactly at a forbidden page.
#pragma once
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "eng/cpuexp/cpu_experts.h"

using namespace eng;
using quant::Isa;
using quant::Type;

inline int failures = 0;
#define CHECK(c) \
    do { if (!(c)) { if (++failures < 20) std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

struct Guarded {
    std::uint8_t *base, *data;
    explicit Guarded(std::size_t n) {
        const std::size_t body = (n + 4095) / 4096 * 4096;
        base = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, body + 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        DWORD old;
        if (!base || !VirtualProtect(base + body, 4096, PAGE_NOACCESS, &old)) std::abort();
        data = base + body - n;
    }
    ~Guarded() { VirtualFree(base, 0, MEM_RELEASE); }
    Guarded(const Guarded&) = delete;
};

inline void randomize(Type t, std::uint8_t* w, std::int64_t bytes, std::mt19937& r) {
    for (std::int64_t i = 0; i < bytes; ++i) w[i] = static_cast<std::uint8_t>(r());
    const auto bb = quant::type_traits(t)->block_bytes;
    for (std::int64_t i = 0; i < bytes; i += bb) {
        const unsigned h = ((4 + r() % 2) << 10) | (r() & 0x83ff);      // 2^-11 to 2^-9, both signs
        if (t == Type::MXFP4) w[i] = static_cast<std::uint8_t>(115 + r() % 6);
        else if (t == Type::IQ1_M)
            for (int j = 0; j < 4; ++j) w[i + 49 + 2 * j] = static_cast<std::uint8_t>((w[i + 49 + 2 * j] & 15) | (((h >> (4 * j)) & 15) << 4));
        else w[i] = static_cast<std::uint8_t>(h), w[i + 1] = static_cast<std::uint8_t>(h >> 8);
    }
}
