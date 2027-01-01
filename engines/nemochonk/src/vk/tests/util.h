// Shared by the tests and the benchmark: checks, random weights in every block format.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "quant/quant.h"
#include "vk/kernels.h"

namespace vkt {
using namespace eng::vk;

inline int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            ++vkt::g_failures;                                                   \
        }                                                                        \
    } while (0)

inline void must(const Status& s, const char* what) {
    if (s.ok()) return;
    std::printf("FATAL %s: %s: %s\n", what, err_name(s.err), s.msg.c_str());
    std::exit(1);
}
template <class T>
T must(Result<T> r, const char* what) {
    must(r.status(), what);
    return std::move(*r);
}

inline eng::quant::Type qtype(WType t) { return static_cast<eng::quant::Type>(static_cast<uint32_t>(t)); }

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    uint64_t bits() { return g(); }
    float uniform(float a, float b) { return a + (b - a) * static_cast<float>(g() >> 40) * 0x1p-24f; }
    float normal() { return std::normal_distribution<float>(0.0f, 1.0f)(g); }
};

// Positive half of the form 1.m * 2^e, e in [-12, -9]: the magnitude of real block scales.
inline uint16_t random_scale(Rng& r) {
    const uint64_t b = r.bits();
    return static_cast<uint16_t>(((3 + (b & 3)) << 10) | ((b >> 8) & 1023));
}

// Random valid blocks. Every index, sign and scale field takes all its values.
inline void random_weights(WType t, uint8_t* dst, uint64_t bytes, Rng& r) {
    uint64_t i = 0;
    for (; i + 8 <= bytes; i += 8) { const uint64_t v = r.bits(); std::memcpy(dst + i, &v, 8); }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(r.bits());
    auto put16 = [&](uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); };
    const auto* tr = eng::quant::type_traits(qtype(t));
    for (uint64_t b = 0; b + tr->block_bytes <= bytes; b += tr->block_bytes) {
        uint8_t* p = dst + b;
        switch (t) {
            case WType::F32: { const float v = 0.01f * r.normal(); std::memcpy(p, &v, 4); break; }
            case WType::BF16: put16(p, static_cast<uint16_t>((r.bits() & 0x807f) | ((112 + r.bits() % 12) << 7))); break;
            case WType::Q5_K: put16(p, random_scale(r)); put16(p + 2, random_scale(r)); break;
            case WType::IQ1_M: {
                const uint16_t d = random_scale(r);
                for (int k = 0; k < 4; ++k) p[49 + 2 * k] = static_cast<uint8_t>((p[49 + 2 * k] & 15) | (((d >> (4 * k)) & 15) << 4));
                break;
            }
            case WType::MXFP4: p[0] = static_cast<uint8_t>(112 + r.bits() % 12); break;
            default: put16(p, random_scale(r)); break;
        }
    }
}

struct Args {
    bool validation = false;
    std::vector<std::string> rest;
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i)
            if (!std::strcmp(argv[i], "--validation")) validation = true; else rest.emplace_back(argv[i]);
    }
    bool has(const char* s) const { for (auto& a : rest) if (a == s) return true; return false; }
    std::string value(const char* key, const char* def = "") const {
        for (size_t i = 0; i + 1 < rest.size(); ++i) if (rest[i] == key) return rest[i + 1];
        return def;
    }
};

inline DeviceOptions device_options(const Args& a) {
    DeviceOptions o;
    o.validation = a.validation;
    o.validation_sync = a.validation;
    return o;
}

inline int finish(const Device& dev, const Args& a) {
    if (a.validation) {
        const auto m = dev.validation_messages();
        std::printf("validation layer active: %s, messages: %zu\n", dev.validation_active() ? "yes" : "NO", m.size());
        for (const auto& s : m) std::printf("  %s\n", s.c_str());
        if (!m.empty() || !dev.validation_active()) ++g_failures;
    }
    std::printf(g_failures ? "%d FAILURES\n" : "all passed\n", g_failures);
    return g_failures ? 1 : 0;
}

}  // namespace vkt
