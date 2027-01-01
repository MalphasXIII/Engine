// Shared by the attention shaders: rotation, roundings, packed rows. One lane holds one element of a run of 64.
#extension GL_KHR_shader_subgroup_shuffle : require
#include "common.glsl"
#include "math.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefV4 { vec4 v[]; };

const uint KV_WORDS = 72, KEY_WORDS = 17, IQ_WORDS = 36, SEL_STRIDE = 512, CAND_STRIDE = 2048;

float pow2(int e) { return uintBitsToFloat(uint(e + 127) << 23); }
int exponent(float a) { return int(floatBitsToUint(a) >> 23) - 127; }       // a >= 0
float pow2_ceil(float a) {
    const uint b = floatBitsToUint(a);
    return uintBitsToFloat(((b >> 23) + ((b & 0x7fffffu) != 0 ? 1u : 0u)) << 23);
}
float round_mini(float x, int mantissa, int min_exp, float limit) {
    const float a = abs(x);
    const int e = max(exponent(a), min_exp);
    const float r = min(roundEven(a * pow2(mantissa - e)) * pow2(e - mantissa), limit);
    return x < 0.0 ? -r : r;
}
float round_fp8(float x) { return round_mini(x, 3, -6, 448.0); }
float round_fp4(float x) { return round_mini(x, 1, 0, 6.0); }
// Nibble of a rounded fp4 value: sign in bit 3 (never set for zero), rank in bits 0..2.
uint fp4_code(float r) {
    const float a = abs(r);
    const uint rank = uint(a < 2.0 ? 2.0 * a : a < 4.0 ? a + 2.0 : 0.5 * a + 4.0);
    return rank | (r < 0.0 ? 8u : 0u);
}
float fp4_value(uint c) {
    const uint r = c & 7u;
    const float a = r < 4 ? 0.5 * float(r) : r < 6 ? float(r) - 2.0 : 2.0 * float(r) - 8.0;
    return (c & 8u) != 0 ? -a : a;
}
uint e4m3_code(float s) {                                // s: a positive e4m3 value
    if (s < 0.015625) return uint(s * 512.0);
    const uint b = floatBitsToUint(s);
    return (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
float e4m3_value(uint c) {
    return c < 8u ? float(c) * 0.001953125 : uintBitsToFloat((((c >> 3) + 120u) << 23) | ((c & 7u) << 20));
}
// The lane holds element i of the rotated run; cs is its (cos, sin).
float rotate(float x, vec2 cs) {
    const float o = subgroupShuffleXor(x, 1u);
    return (gl_SubgroupInvocationID & 1u) == 0 ? x * cs.x - o * cs.y : o * cs.y + x * cs.x;
}
float rotate_back(float x, vec2 cs) { return rotate(x, vec2(cs.x, -cs.y)); }
vec2 rope_at(uint64_t table, uint row) {
    const uint k = gl_SubgroupInvocationID / 2;
    RefF32 t = RefF32(table + uint64_t(row) * 256);
    return vec2(t.v[2 * k], t.v[2 * k + 1]);
}
// Order-preserving integer for a score. 0 means excluded; -0 and +0 are equal.
uint sort_key(float f) {
    const uint b = f == 0.0 ? 0u : floatBitsToUint(f);
    return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}
