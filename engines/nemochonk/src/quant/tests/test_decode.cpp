// Traits, half conversion, and decoders against vectors produced by ggml.
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "fixtures_ggml.inc"
#include "quant/quant.h"

using namespace eng::quant;

static int failures = 0;
#define CHECK(c) \
    do { if (!(c)) { ++failures; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static void traits() {
    const int64_t expert = 5120LL * 2304 * 384;
    CHECK(row_bytes(Type::Q1_0, expert) == 637009920);
    CHECK(row_bytes(Type::IQ1_S, expert) == 884736000);
    CHECK(row_bytes(Type::IQ1_M, expert) == 990904320);
    CHECK(row_bytes(Type::IQ2_XXS, expert) == 1167851520);
    CHECK(row_bytes(Type::IQ2_XS, expert) == 1309409280);
    CHECK(row_bytes(Type::IQ2_S, 256) == 82);
    CHECK(row_bytes(Type::Q5_K, 1280LL * 32768) == 28835840);
    CHECK(row_bytes(Type::IQ4_NL, 32) == 18);
    CHECK(row_bytes(Type::Q8_0, 32) == 34);
    CHECK(row_bytes(Type::MXFP4, 32) == 17);
    CHECK(row_bytes(Type::IQ1_S, 128) == -1);
    CHECK(type_traits(2u) == nullptr);
    float f = 7.0f;
    CHECK(!decode_row(Type::Q1_0, "", &f, 1) && f == 7.0f);
}

static void half() {
    for (unsigned h = 0; h < 65536; ++h) {
        const float got = half_to_float(static_cast<uint16_t>(h));
        const int e = (h >> 10) & 31, m = h & 1023;
        if (e == 31 && m) { CHECK(std::isnan(got)); continue; }
        double want = e == 31 ? INFINITY : e ? std::ldexp(1024.0 + m, e - 25) : std::ldexp(double(m), -24);
        if (h & 0x8000) want = -want;
        CHECK(std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(static_cast<float>(want)));
    }
}

static void fixtures() {
    size_t count = 0;
    all_types(count);
    CHECK(std::size(kFixtures) == count);
    for (const Fixture& f : kFixtures) {
        CHECK(row_bytes(static_cast<Type>(f.type), f.n) == f.bytes);
        std::vector<float> out(static_cast<size_t>(f.n));
        CHECK(decode_row(static_cast<Type>(f.type), f.src, out.data(), f.n));
        CHECK(std::memcmp(out.data(), f.want, out.size() * 4) == 0);
        std::printf("fixture %-8s %d values\n", type_traits(f.type)->name, f.n);
    }
}

int main() {
    traits();
    half();
    fixtures();
    std::printf("%s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
