// Scalar reference decoders. Written from the block layouts, one element at a time.
#include <bit>
#include <cmath>
#include <iterator>
#include <vector>

#include "kernels.h"

namespace eng::quant {
namespace {

constexpr TypeTraits kTypes[] = {
    {Type::F32, "F32", 1, 4},
    {Type::BF16, "BF16", 1, 2},
    {Type::Q8_0, "Q8_0", 32, 2 + 32},
    {Type::Q5_K, "Q5_K", 256, 2 + 2 + 12 + 32 + 128},
    {Type::IQ4_NL, "IQ4_NL", 32, 2 + 16},
    {Type::MXFP4, "MXFP4", 32, 1 + 16},
    {Type::IQ2_S, "IQ2_S", 256, 2 + 32 + 32 + 8 + 8},
    {Type::IQ2_XS, "IQ2_XS", 256, 2 + 64 + 8},
    {Type::IQ2_XXS, "IQ2_XXS", 256, 2 + 64},
    {Type::IQ1_M, "IQ1_M", 256, 32 + 16 + 8},
    {Type::IQ1_S, "IQ1_S", 256, 2 + 32 + 16},
    {Type::Q1_0, "Q1_0", 128, 2 + 16},
};

uint16_t u16_at(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t u32_at(const uint8_t* p) { return u16_at(p) | (static_cast<uint32_t>(u16_at(p + 2)) << 16); }
float half_at(const uint8_t* p) { return half_to_float(u16_at(p)); }

// Element j (0..7) of a codebook entry: byte j of the little-endian 64-bit word.
int grid_u8(uint64_t entry, int j) { return static_cast<uint8_t>(entry >> (8 * j)); }
int grid_i8(uint64_t entry, int j) { return static_cast<int8_t>(entry >> (8 * j)); }

// Two of the IQ2 formats store 7 sign bits for 8 elements; the 8th makes the number of minus
// signs even.
unsigned signs8(unsigned s7) { return s7 | ((std::popcount(s7) & 1u) << 7); }

// 8 elements of an IQ2 format: +-scale * entry, minus where the sign bit is set.
void iq2_group(float scale, uint64_t entry, unsigned signs, float* y) {
    for (int j = 0; j < 8; ++j) {
        const float v = scale * static_cast<float>(grid_u8(entry, j));
        y[j] = ((signs >> j) & 1) ? -v : v;
    }
}

// 8 elements of an IQ1 format: scale * (g + shift), g in {-1,0,1}, shift = +1/8 or -1/8.
void iq1_group(float scale, unsigned index, bool minus, float* y) {
    const float shift = minus ? -0.125f : 0.125f;
    for (int j = 0; j < 8; ++j)
        y[j] = scale * (static_cast<float>(grid_i8(detail::iq1_grid[index], j)) + shift);
}

// [f16 d][16 bytes: bit = 1 -> +d, 0 -> -d]
void block_q1_0(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int i = 0; i < 128; ++i) y[i] = ((b[2 + i / 8] >> (i % 8)) & 1) ? d : -d;
}

// [f16 d][u8 lo[32]][u16 h[8]]
// h, one per 32 elements: 4 x 3 high index bits | 3-bit scale k << 12 | shift sign << 15.
void block_iq1_s(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int g8 = 0; g8 < 32; ++g8) {
        const unsigned h = u16_at(b + 34 + 2 * (g8 / 4));
        const unsigned index = b[2 + g8] | (((h >> (3 * (g8 % 4))) & 7) << 8);
        const unsigned k = (h >> 12) & 7;
        iq1_group(d * static_cast<float>(2 * k + 1), index, (h >> 15) != 0, y + 8 * g8);
    }
}

// [u8 lo[32]][32 nibbles][u16 s[4]]
// Nibble, one per 8 elements: 3 high index bits | shift sign << 3.
// s: 4 x 3-bit scale k, one per 16 elements; the 4 top nibbles together are the f16 d.
void block_iq1_m(const uint8_t* b, float* y) {
    const uint8_t* s = b + 48;
    unsigned dbits = 0;
    for (int i = 0; i < 4; ++i) dbits |= static_cast<unsigned>(u16_at(s + 2 * i) >> 12) << (4 * i);
    const float d = half_to_float(static_cast<uint16_t>(dbits));
    for (int g8 = 0; g8 < 32; ++g8) {
        const unsigned nib = (b[32 + g8 / 2] >> (4 * (g8 % 2))) & 15;
        const unsigned index = b[g8] | ((nib & 7) << 8);
        const int g16 = g8 / 2;
        const unsigned k = (u16_at(s + 2 * (g16 / 4)) >> (3 * (g16 % 4))) & 7;
        iq1_group(d * static_cast<float>(2 * k + 1), index, (nib & 8) != 0, y + 8 * g8);
    }
}

// [f16 d] then per 32 elements 8 bytes: [u8 index[4]][u32: 4 x 7 sign bits | 4-bit scale k << 28]
// Value = +-d (2k+1)/8 g.
void block_iq2_xxs(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int g8 = 0; g8 < 32; ++g8) {
        const uint8_t* p = b + 2 + 8 * (g8 / 4);
        const uint32_t hi = u32_at(p + 4);
        const float scale = d * static_cast<float>(2 * (hi >> 28) + 1) * 0.125f;
        const unsigned signs = signs8((hi >> (7 * (g8 % 4))) & 127);
        iq2_group(scale, detail::iq2xxs_grid[p[g8 % 4]], signs, y + 8 * g8);
    }
}

// [f16 d][u16 q[32]: 9-bit index | 7 sign bits << 9][16 nibbles: scale k, one per 16 elements]
void block_iq2_xs(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int g8 = 0; g8 < 32; ++g8) {
        const unsigned q = u16_at(b + 2 + 2 * g8);
        const int g16 = g8 / 2;
        const unsigned k = (b[66 + g16 / 2] >> (4 * (g16 % 2))) & 15;
        const float scale = d * static_cast<float>(2 * k + 1) * 0.125f;
        iq2_group(scale, detail::iq2xs_grid[q & 511], signs8(q >> 9), y + 8 * g8);
    }
}

// [f16 d][u8 lo[32]][u8 signs[32]][32 x 2 high index bits][16 nibbles: scale k, one per 16]
// Here all 8 sign bits are stored.
void block_iq2_s(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int g8 = 0; g8 < 32; ++g8) {
        const unsigned high = (b[66 + g8 / 4] >> (2 * (g8 % 4))) & 3;
        const unsigned index = b[2 + g8] | (high << 8);
        const int g16 = g8 / 2;
        const unsigned k = (b[74 + g16 / 2] >> (4 * (g16 % 2))) & 15;
        const float scale = d * static_cast<float>(2 * k + 1) * 0.125f;
        iq2_group(scale, detail::iq2s_grid[index], b[34 + g8], y + 8 * g8);
    }
}

// [f16 d][32 nibbles]: elements 0..15 in the low nibbles, 16..31 in the high nibbles.
void block_iq4_nl(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int i = 0; i < 32; ++i) {
        const unsigned code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
        y[i] = d * static_cast<float>(detail::iq4nl_values[code]);
    }
}

// [f16 d][f16 dmin][12 bytes: 8 x 6-bit scale, 8 x 6-bit min][u8 hi[32]][u8 lo[128]]
// 8 sub-blocks of 32. Value = d * scale * q - dmin * min, q on 5 bits.
void block_q5_K(const uint8_t* b, float* y) {
    const float d = half_at(b), dmin = half_at(b + 2);
    const uint8_t* s = b + 4;
    const uint8_t* hi = b + 16;
    const uint8_t* lo = b + 48;
    for (int sb = 0; sb < 8; ++sb) {
        // Sub-blocks 0..3 sit in the low 6 bits of s[0..3] (scale) and s[4..7] (min); the top
        // 2 bits of those bytes complete sub-blocks 4..7, whose low 4 bits are in s[8..11].
        unsigned scale, min;
        if (sb < 4) {
            scale = s[sb] & 63;
            min = s[4 + sb] & 63;
        } else {
            const int r = sb - 4;
            scale = (s[8 + r] & 15) | ((s[r] >> 6) << 4);
            min = (s[8 + r] >> 4) | ((s[4 + r] >> 6) << 4);
        }
        const float step = d * static_cast<float>(scale);
        const float base = dmin * static_cast<float>(min);
        for (int i = 0; i < 32; ++i) {
            const unsigned l = (lo[32 * (sb / 2) + i] >> (4 * (sb % 2))) & 15;
            const unsigned q = l | (((hi[i] >> sb) & 1u) << 4);
            y[32 * sb + i] = step * static_cast<float>(q) - base;
        }
    }
}

// [f16 d][int8 q[32]]
void block_q8_0(const uint8_t* b, float* y) {
    const float d = half_at(b);
    for (int i = 0; i < 32; ++i) y[i] = d * static_cast<float>(static_cast<int8_t>(b[2 + i]));
}

// [u8 e][32 nibbles E2M1, low nibbles first]. Value = 2^(e-127) * E2M1.
// The OCP MX spec makes e = 255 a NaN; like ggml we decode it as a plain exponent.
void block_mxfp4(const uint8_t* b, float* y) {
    static constexpr float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int i = 0; i < 32; ++i) {
        const unsigned code = (b[1 + i % 16] >> (4 * (i / 16))) & 15;
        const float v = std::ldexp(e2m1[code & 7], b[0] - 127);
        y[i] = (code > 8) ? -v : v;  // code 8 is -0, decoded as +0
    }
}

void block_bf16(const uint8_t* b, float* y) { *y = std::bit_cast<float>(static_cast<uint32_t>(u16_at(b)) << 16); }
void block_f32(const uint8_t* b, float* y) { *y = std::bit_cast<float>(u32_at(b)); }

using BlockFn = void (*)(const uint8_t*, float*);

BlockFn block_decoder(Type t) {
    switch (t) {
        case Type::F32: return block_f32;
        case Type::BF16: return block_bf16;
        case Type::Q8_0: return block_q8_0;
        case Type::Q5_K: return block_q5_K;
        case Type::IQ4_NL: return block_iq4_nl;
        case Type::MXFP4: return block_mxfp4;
        case Type::IQ2_S: return block_iq2_s;
        case Type::IQ2_XS: return block_iq2_xs;
        case Type::IQ2_XXS: return block_iq2_xxs;
        case Type::IQ1_M: return block_iq1_m;
        case Type::IQ1_S: return block_iq1_s;
        case Type::Q1_0: return block_q1_0;
    }
    return nullptr;
}

}  // namespace

const TypeTraits* all_types(size_t& count) {
    count = std::size(kTypes);
    return kTypes;
}

const TypeTraits* type_traits(Type t) {
    for (const TypeTraits& tr : kTypes)
        if (tr.id == t) return &tr;
    return nullptr;
}

const TypeTraits* type_traits(uint32_t gguf_id) { return type_traits(static_cast<Type>(gguf_id)); }

int64_t row_bytes(Type t, int64_t n) {
    const TypeTraits* tr = type_traits(t);
    if (!tr || n < 0 || n % tr->block_elems != 0) return -1;
    return n / tr->block_elems * tr->block_bytes;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 31;
    const uint32_t man = h & 1023;
    if (exp == 31) return std::bit_cast<float>(sign | 0x7f800000u | (man << 13) | (man ? 0x400000u : 0u));
    if (exp != 0) return std::bit_cast<float>(sign | ((exp + 112) << 23) | (man << 13));
    const float v = static_cast<float>(man) * 0x1p-24f;  // zero or subnormal: man * 2^-24
    return sign ? -v : v;
}

bool decode_row(Type t, const void* src, float* dst, int64_t n) {
    if (row_bytes(t, n) < 0) return false;
    const TypeTraits& tr = *type_traits(t);
    const BlockFn fn = block_decoder(t);
    const uint8_t* b = static_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < n; i += tr.block_elems, b += tr.block_bytes) fn(b, dst + i);
    return true;
}

bool matvec_ref(Type t, const void* w, int64_t rows, int64_t cols, const float* x, float* y) {
    const int64_t stride = row_bytes(t, cols);
    if (stride < 0 || rows < 0) return false;
    std::vector<float> row(static_cast<size_t>(cols));
    const uint8_t* p = static_cast<const uint8_t*>(w);
    for (int64_t r = 0; r < rows; ++r, p += stride) {
        decode_row(t, p, row.data(), cols);
        double acc = 0.0;
        for (int64_t c = 0; c < cols; ++c) acc += static_cast<double>(row[c]) * static_cast<double>(x[c]);
        y[r] = static_cast<float>(acc);
    }
    return true;
}

}  // namespace eng::quant
