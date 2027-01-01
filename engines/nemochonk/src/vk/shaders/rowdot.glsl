// Dot product of one weight row with BATCH activation vectors. One invocation = one row, so every
// activation read is uniform over the workgroup and goes through the scalar cache, while the
// weights are decoded once for the whole batch.
//
// Formats are reduced to "segments": 8, 32 or 64 elements given as packed bytes e, with
// weight = f * (e + o); the segment adds f * (sum(e * x) + o * sum(x)) to the result.
layout(constant_id = 0) const uint MODE = 0;
layout(constant_id = 1) const uint BATCH = 1;

// GGUF type ids.
const uint T_F32 = 0, T_Q8_0 = 8, T_Q5_K = 13, T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ1_S = 19, T_IQ1_M = 29, T_BF16 = 30, T_MXFP4 = 39, T_Q1_0 = 41, T_S2 = 102;

uint64_t g_x;           // activation records
uint g_nvec;
uint g_slot[BATCH];
float g_sum[BATCH];

// One decoded block: payload words and scales. Private arrays, so that a "part" of a block can be
// picked by a loop counter. Above 16 entries the compiler would put them in scratch memory.
uint g_q[16];
uint g_h[8];
uvec4 g_l[8];
float g_f[2];

// The compiler hoists every activation load of a loop body and has 106 scalar registers for them;
// beyond that it spills. PARTS runs the parts of a block unrolled when their activations fit, and
// as a real loop otherwise.
const uint GROUP_DWORDS = MODE == MODE_F32 ? 64 : MODE == MODE_F16 ? 32 : 16;
const bool LOOPED = GROUP_DWORDS * BATCH > 32;
#define PARTS(N, CALL)                                                  \
    if (LOOPED) { [[dont_unroll]] for (uint n = 0; n < N; ++n) CALL; }  \
    else { [[unroll]] for (uint n = 0; n < N; ++n) CALL; }

// Every invocation reads its own row, so 64 rows compete for the caches: reading less than a
// 128-byte line per step makes the hardware fetch the same line again and again. CHUNKED loads K
// blocks at once into registers, then decodes them one by one from r[]. K was chosen by timing 2
// and 4 on the int8 path: 4 is 3 to 5% faster for Q1_0 with one vector, 2 is up to 25% faster with
// 4 or 8 vectors.
#define CHUNKED(J, K, VEC, BLOCK_BYTES, GROUPS, DECODE)                                               \
    for (uint g0 = 0; g0 < cols / 64; g0 += GROUPS * K, at += BLOCK_BYTES * K) {                      \
        VEC c[J];                                                                                     \
        [[unroll]] for (uint k = 0; k < K; ++k)                                                       \
            if (k == 0 || g0 + GROUPS * k < cols / 64) {                                              \
                const uint i = (at + BLOCK_BYTES * k) >> 2;                                           \
                [[unroll]] for (uint j = 0; j < J; ++j) c[j][k] = w.v[i + j];                         \
            }                                                                                         \
        [[dont_unroll]] for (uint k = 0; k < K; ++k) {                                                \
            const uint g = g0 + GROUPS * k;                                                           \
            if (g >= cols / 64) break;                                                                \
            uint r[J];                                                                                \
            [[unroll]] for (uint j = 0; j < J; ++j) r[j] = c[j][k];                                   \
            const bool odd = ((at + BLOCK_BYTES * k) & 2u) != 0;                                      \
            DECODE                                                                                    \
        }                                                                                             \
    }

float half_lo(uint w) { return unpackHalf2x16(w).x; }
float half_hi(uint w) { return unpackHalf2x16(w).y; }
uint cross16(uint a, uint b) { return (a >> 16) | (b << 16); }
f16vec2 pair16(uint w) { return unpackFloat2x16(w); }
uint record(uint g, uint v) { return g * g_nvec + g_slot[v]; }

float byte_f32(uint e, bool sgn, uint j) {
    return sgn ? float(bitfieldExtract(int(e), int(8 * j), 8)) : float((e >> (8 * j)) & 255u);
}
float16_t dot4_f16(uint e, bool sgn, uint rec, uint k) {
    const uint x0 = RefH(g_x).g[rec].h[2 * k], x1 = RefH(g_x).g[rec].h[2 * k + 1];
    f16vec2 b02, b13;
    if (sgn) {
        const i8vec4 b = unpack8(int(e));
        b02 = f16vec2(b.xz); b13 = f16vec2(b.yw);
    } else {
        const u8vec4 b = unpack8(e);
        b02 = f16vec2(b.xz); b13 = f16vec2(b.yw);
    }
    const f16vec2 r = b02 * pair16((x0 & 0xffffu) | (x1 << 16)) + b13 * pair16((x0 >> 16) | (x1 & 0xffff0000u));
    return r.x + r.y;
}

#define SEGMENT(NAME, NDW, SUM_I, SUM_F, SUM_H)                                                        \
void NAME(uint g, uint part, uint e[NDW], bool sgn, float f, float o) {                                \
    if (MODE == MODE_F32) {                                                                            \
        float s[BATCH];                                                                                \
        [[unroll]] for (uint v = 0; v < BATCH; ++v) s[v] = 0.0;                                        \
        [[dont_unroll]] for (uint k = 0; k < NDW; k += 2)                                              \
            [[unroll]] for (uint j = 0; j < 8; ++j) {                                                  \
                const float b = byte_f32(e[k + j / 4], sgn, j % 4);                                    \
                [[unroll]] for (uint v = 0; v < BATCH; ++v)                                            \
                    s[v] = fma(b, RefF(g_x).g[record(g, v)].x[4 * (part * NDW + k) + j], s[v]);        \
            }                                                                                          \
        [[unroll]] for (uint v = 0; v < BATCH; ++v)                                                    \
            g_sum[v] += f * (s[v] + o * RefF(g_x).g[record(g, v)].SUM_F);                              \
    } else if (MODE == MODE_F16) {                                                                     \
        float16_t s[BATCH];                                                                            \
        [[unroll]] for (uint v = 0; v < BATCH; ++v) s[v] = float16_t(0.0);                             \
        [[dont_unroll]] for (uint k = 0; k < NDW; k += 2)                                              \
            [[unroll]] for (uint j = 0; j < 2; ++j)                                                    \
                [[unroll]] for (uint v = 0; v < BATCH; ++v)                                            \
                    s[v] += dot4_f16(e[k + j], sgn, record(g, v), part * NDW + k + j);                 \
        [[unroll]] for (uint v = 0; v < BATCH; ++v) {                                                  \
            const uint rec = record(g, v);                                                             \
            g_sum[v] += f * RefH(g_x).g[rec].scale * (float(s[v]) + o * RefH(g_x).g[rec].SUM_H);       \
        }                                                                                              \
    } else {                                                                                           \
        [[unroll]] for (uint v = 0; v < BATCH; ++v) {                                                  \
            const uint rec = record(g, v);                                                             \
            int s = 0;                                                                                 \
            [[unroll]] for (uint k = 0; k < NDW; ++k)                                                  \
                s += dotPacked4x8EXT(int(e[k]), int(RefI(g_x).g[rec].a[part * NDW + k]));              \
            g_sum[v] += f * (RefI(g_x).g[rec].scale * (float(s) + o * SUM_I));                         \
        }                                                                                              \
    }                                                                                                  \
}
float sum8_i(uint rec, uint part) { return float(bitfieldExtract(int(RefI(g_x).g[rec].s8[part / 2]), int(16 * (part % 2)), 16)); }
SEGMENT(segment8, 2, sum8_i(rec, part), s8[part], s8[part])
SEGMENT(segment32, 8, RefI(g_x).g[rec].s32[part], s32[part], s32[part])
SEGMENT(segment64, 16, RefI(g_x).g[rec].s64, s64, s64)

// ---- Q1_0: [f16 d][128 bits], +d where the bit is set, -d elsewhere --------------------------

uint spread_nibble(uint n) { return (n * 0x00204081u) & 0x01010101u; }   // bit j -> byte j
uint spread(uint w, uint k) {   // four of the 32 weights of w as bytes 0/1, matching activation dword k
    return MODE == MODE_I8_PLANAR ? (w >> k) & 0x01010101u : spread_nibble(bitfieldExtract(w, int(4 * k), 4));
}
void q1_0_part64(uint g, uint n) {
    uint e[16];
    [[unroll]] for (uint k = 0; k < 8; ++k) { e[k] = spread(g_q[2 * n], k); e[8 + k] = spread(g_q[2 * n + 1], k); }
    segment64(g + n, 0, e, false, 2.0 * g_f[n / 2], -0.5);
}
void q1_0_part32(uint g, uint n) {
    const uint w = g_q[n], half32 = n % 2;
    const float d = g_f[n / 4];
    g += n / 2;
    if (MODE == MODE_F32) {
        float s[BATCH];
        [[unroll]] for (uint v = 0; v < BATCH; ++v) s[v] = 0.0;
        [[dont_unroll]] for (uint c = 0; c < 32; c += 8)
            [[unroll]] for (uint k = 0; k < 8; ++k) {
                const uint m = uint(bitfieldExtract(int(w), int(c + k), 1));
                [[unroll]] for (uint v = 0; v < BATCH; ++v)
                    s[v] += uintBitsToFloat(floatBitsToUint(RefF(g_x).g[record(g, v)].x[32 * half32 + c + k]) & m);
            }
        [[unroll]] for (uint v = 0; v < BATCH; ++v)
            g_sum[v] += 2.0 * d * (s[v] - 0.5 * RefF(g_x).g[record(g, v)].s32[half32]);
    } else if (MODE == MODE_F16) {
        // Elements k and k+16 share a dword; flip their signs together where the bit is clear.
        f16vec2 s[BATCH];
        [[unroll]] for (uint v = 0; v < BATCH; ++v) s[v] = f16vec2(0.0);
        [[dont_unroll]] for (uint c = 0; c < 16; c += 4)
            [[unroll]] for (uint k = 0; k < 4; ++k) {
                const uint flip = (~w << (15 - c - k)) & 0x80008000u;
                [[unroll]] for (uint v = 0; v < BATCH; ++v) {
                    const uint rec = record(g, v), i = 16 * half32 + c / 2 + k / 2;
                    const uint a = RefH(g_x).g[rec].h[i], b = RefH(g_x).g[rec].h[i + 8];
                    s[v] += pair16(((k % 2) == 0 ? (a & 0xffffu) | (b << 16) : (a >> 16) | (b & 0xffff0000u)) ^ flip);
                }
            }
        [[unroll]] for (uint v = 0; v < BATCH; ++v)
            g_sum[v] += d * RefH(g_x).g[record(g, v)].scale * (float(s[v].x) + float(s[v].y));
    } else {
        uint e[8];
        [[unroll]] for (uint k = 0; k < 8; ++k) e[k] = spread(w, k);
        segment32(g, half32, e, false, 2.0 * d, -0.5);
    }
}
// Pairs of 18-byte blocks (256 elements); the row must start on 4 bytes.
void row_q1_0(RefU32 w, uint at, uint cols) {
    CHUNKED(9, 2, uvec2, 36, 4,
        [[unroll]] for (uint j = 0; j < 4; ++j) { g_q[j] = cross16(r[j], r[j + 1]); g_q[4 + j] = r[5 + j]; }
        g_f[0] = half_lo(r[0]);
        g_f[1] = half_hi(r[4]);
        if (GROUP_DWORDS == 16 && !LOOPED) { [[unroll]] for (uint n = 0; n < 4; ++n) q1_0_part64(g, n); }
        else { PARTS(8, q1_0_part32(g, n)) })
}

// ---- IQ formats: [f16 d][payload], a size that is only a multiple of 2 -----------------------

// Payload dword j and the scale d of a block that starts on 2 or 4 bytes, from the raw dwords.
#define PAYLOAD(j) (odd ? r[(j) + 1] : cross16(r[j], r[(j) + 1]))
#define PAYLOAD_D (odd ? half_hi(r[0]) : half_lo(r[0]))

// Entries of the ternary codebook hold g + 1 in each byte.
layout(constant_id = 3) const uint COMPACT_GRID = 0;   // 1: 16-bit entries, 2 bits per element
uvec2 ternary(uint64_t grid, uint index) {
    if (COMPACT_GRID == 0) return RefGrid(grid).v[index];
    const uint t = (RefU32(grid + 16384ul).v[index >> 1] >> (16 * (index & 1u))) & 0xffffu;
    uvec2 b = uvec2(t & 255u, t >> 8);
    b = (b | (b << 12)) & 0x000f000fu;
    return (b | (b << 6)) & 0x03030303u;
}

void iq1_s_part(uint g, uint n, uint64_t grid) {
    const uint lo = g_q[n];
    const uint h = (g_h[n / 2] >> (16 * (n % 2))) & 0xffffu;
    uint e[8];
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uvec2 t = ternary(grid, bitfieldExtract(lo, int(8 * j), 8) | (bitfieldExtract(h, int(3 * j), 3) << 8));
        e[2 * j] = t.x;
        e[2 * j + 1] = t.y;
    }
    segment32(g + n / 2, n % 2, e, false, g_f[0] * float(2 * bitfieldExtract(h, 12, 3) + 1), (h >> 15) != 0 ? -1.125 : -0.875);
}
void row_iq1_s(RefU32 w, uint at, uint cols, uint64_t grid) {
    CHUNKED(13, 2, uvec2, 50, 4,
        g_f[0] = PAYLOAD_D;
        [[unroll]] for (uint j = 0; j < 8; ++j) g_q[j] = PAYLOAD(j);
        [[unroll]] for (uint j = 0; j < 4; ++j) g_h[j] = PAYLOAD(8 + j);
        PARTS(8, iq1_s_part(g, n, grid)))
}

void iq1_m_part(uint g, uint n, uint64_t grid) {
    const uint nib = bitfieldExtract(g_h[n / 8], int(4 * (n % 8)), 4);
    const uint g16 = n / 2;
    const uint k = bitfieldExtract(g_h[4 + g16 / 8], int(16 * ((g16 / 4) % 2) + 3 * (g16 % 4)), 3);
    const uvec2 t = ternary(grid, bitfieldExtract(g_q[n / 4], int(8 * (n % 4)), 8) | ((nib & 7u) << 8));
    uint e[2] = uint[2](t.x, t.y);
    segment8(g + n / 8, n % 8, e, false, g_f[0] * float(2 * k + 1), (nib & 8u) != 0 ? -1.125 : -0.875);
}
void iq1_m_part32(uint g, uint n, uint64_t grid) { [[unroll]] for (uint j = 0; j < 4; ++j) iq1_m_part(g, 4 * n + j, grid); }
void row_iq1_m(RefU32 w, uint at, uint cols, uint64_t grid) {
    CHUNKED(14, 2, uvec2, 56, 4,
        [[unroll]] for (uint j = 0; j < 8; ++j) g_q[j] = r[j];
        [[unroll]] for (uint j = 0; j < 6; ++j) g_h[j] = r[8 + j];
        g_f[0] = half_lo(bitfieldExtract(r[12], 12, 4) | ((r[12] >> 28) << 4) | (bitfieldExtract(r[13], 12, 4) << 8) | ((r[13] >> 28) << 12));
        if (GROUP_DWORDS == 16) { PARTS(8, iq1_m_part32(g, n, grid)) } else { PARTS(32, iq1_m_part(g, n, grid)) })
}

// Negates the bytes of v (all in 1..127) whose bit is set in the nibble s.
uint negate4(uint v, uint s) {
    const uint one = spread_nibble(s);
    return (v ^ ((one << 8) - one)) + one;
}
uint parity8(uint s7) { return s7 | ((uint(bitCount(s7)) & 1u) << 7); }

void iq2_xxs_part(uint g, uint n, uint64_t grid) {
    const uint idx = g_q[2 * n], hi = g_q[2 * n + 1];
    uint e[8];
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uvec2 t = RefGrid(grid).v[bitfieldExtract(idx, int(8 * j), 8)];
        const uint s = parity8(bitfieldExtract(hi, int(7 * j), 7));
        e[2 * j] = negate4(t.x, s & 15u);
        e[2 * j + 1] = negate4(t.y, s >> 4);
    }
    segment32(g + n / 2, n % 2, e, true, g_f[0] * 0.125 * float(2 * (hi >> 28) + 1), 0.0);
}
void row_iq2_xxs(RefU32 w, uint at, uint cols, uint64_t grid) {
    CHUNKED(17, 2, uvec2, 66, 4,
        g_f[0] = PAYLOAD_D;
        [[unroll]] for (uint j = 0; j < 16; ++j) g_q[j] = PAYLOAD(j);
        PARTS(8, iq2_xxs_part(g, n, grid)))
}

void iq2_xs_part(uint g, uint n, uint64_t grid) {
    const uint c = (g_q[n / 2] >> (16 * (n % 2))) & 0xffffu;
    const uint g16 = n / 2;
    const uint k = bitfieldExtract(g_h[g16 / 8], int(4 * (g16 % 8)), 4);
    const uvec2 t = RefGrid(grid).v[c & 511u];
    const uint s = parity8(c >> 9);
    uint e[2] = uint[2](negate4(t.x, s & 15u), negate4(t.y, s >> 4));
    segment8(g + n / 8, n % 8, e, true, g_f[0] * 0.125 * float(2 * k + 1), 0.0);
}
void iq2_xs_part32(uint g, uint n, uint64_t grid) { [[unroll]] for (uint j = 0; j < 4; ++j) iq2_xs_part(g, 4 * n + j, grid); }
void row_iq2_xs(RefU32 w, uint at, uint cols, uint64_t grid) {
    CHUNKED(19, 2, uvec2, 74, 4,
        g_f[0] = PAYLOAD_D;
        [[unroll]] for (uint j = 0; j < 16; ++j) g_q[j] = PAYLOAD(j);
        g_h[0] = PAYLOAD(16);
        g_h[1] = PAYLOAD(17);
        if (GROUP_DWORDS == 16) { PARTS(8, iq2_xs_part32(g, n, grid)) } else { PARTS(32, iq2_xs_part(g, n, grid)) })
}

// ---- Q8_0, Q5_K, BF16 ------------------------------------------------------------------------

void q8_0_part(uint g, uint n) {
    uint e[8];
    [[unroll]] for (uint j = 0; j < 8; ++j) e[j] = g_q[8 * n + j];
    segment32(g, n, e, true, g_f[n], 0.0);
}
// Pairs of 34-byte blocks (64 elements); the row must start on 4 bytes.
void row_q8_0(RefU32 w, uint at, uint cols) {
    CHUNKED(17, 4, uvec4, 68, 1,
        [[unroll]] for (uint j = 0; j < 8; ++j) { g_q[j] = cross16(r[j], r[j + 1]); g_q[8 + j] = r[9 + j]; }
        g_f[0] = half_lo(r[0]);
        g_f[1] = half_hi(r[8]);
        PARTS(2, q8_0_part(g, n)))
}

void q5_k_part(uint g, uint n) {   // n: sub-block of 32
    uint e[8];
    [[unroll]] for (uint j = 0; j < 8; ++j)
        e[j] = ((g_l[j][n / 2] >> (4 * (n % 2))) & 0x0f0f0f0fu) | (((g_h[j] >> n) & 0x01010101u) << 4);
    // Sub-blocks 0..3 have their 6-bit scale and minimum in the low bits of the bytes of words 1
    // and 2; 4..7 have 4 bits in word 3 and the two others on top of those same bytes.
    const int r = int(8 * (n % 4));
    const uint scale = n < 4 ? bitfieldExtract(g_q[0], r, 6) : bitfieldExtract(g_q[2], r, 4) | (bitfieldExtract(g_q[0], r + 6, 2) << 4);
    const uint low = n < 4 ? bitfieldExtract(g_q[1], r, 6) : bitfieldExtract(g_q[2], r + 4, 4) | (bitfieldExtract(g_q[1], r + 6, 2) << 4);
    // weight = f q - m. The segment form f (q + o) would divide m by a scale that can be zero, so
    // the minimum is applied on its own.
    const float m = g_f[1] * float(low);
    g += n / 2;
    segment32(g, n % 2, e, false, g_f[0] * float(scale), 0.0);
    [[unroll]] for (uint v = 0; v < BATCH; ++v) {
        const uint rec = record(g, v);
        if (MODE == MODE_F32) g_sum[v] -= m * RefF(g_x).g[rec].s32[n % 2];
        else if (MODE == MODE_F16) g_sum[v] -= m * (RefH(g_x).g[rec].scale * RefH(g_x).g[rec].s32[n % 2]);
        else g_sum[v] -= m * (RefI(g_x).g[rec].scale * RefI(g_x).g[rec].s32[n % 2]);
    }
}
void row_q5_k(RefU32 w, uint at, uint cols) {
    CHUNKED(44, 2, uvec2, 176, 4,
        g_f[0] = half_lo(r[0]);
        g_f[1] = half_hi(r[0]);
        [[unroll]] for (uint j = 0; j < 3; ++j) g_q[j] = r[1 + j];
        [[unroll]] for (uint j = 0; j < 8; ++j) { g_h[j] = r[4 + j]; g_l[j] = uvec4(r[12 + j], r[20 + j], r[28 + j], r[36 + j]); }
        PARTS(8, q5_k_part(g, n)))
}

void row_bf16(RefU32 w, uint at, uint cols) {   // F32 activations only
    uint i = at >> 2;
    for (uint c = 0; c < cols; c += 64, i += 32) {
        uint q0[8], q1[8], q2[8], q3[8];   // dwords 0..3 of steps of 8 elements
        [[unroll]] for (uint s = 0; s < 8; ++s) { q0[s] = w.v[i + 4 * s]; q1[s] = w.v[i + 4 * s + 1]; q2[s] = w.v[i + 4 * s + 2]; q3[s] = w.v[i + 4 * s + 3]; }
        [[dont_unroll]] for (uint s = 0; s < 8; ++s) {
            const uint q[4] = uint[4](q0[s], q1[s], q2[s], q3[s]);
            [[unroll]] for (uint k = 0; k < 8; ++k) {
                const float a = uintBitsToFloat((k % 2) == 0 ? q[k / 2] << 16 : q[k / 2] & 0xffff0000u);
                [[unroll]] for (uint v = 0; v < BATCH; ++v)
                    g_sum[v] = fma(a, RefF(g_x).g[record(c / 64, v)].x[8 * s + k], g_sum[v]);
            }
        }
    }
}

// ---- MXFP4: [u8 exponent][32 codes of 4 bits: sign, then 0 1 2 3 4 6 8 12 halves] ------------

// Four codes, one per byte, to signed bytes. The magnitude 0 1 2 3 4 6 8 12 is built bit by bit.
uint mxfp4_bytes(uint c) {
    const uint a = c & 0x01010101u, b = (c >> 1) & 0x01010101u, h = (c >> 2) & 0x01010101u;
    const uint v = (a & ~h) | (((b & ~h) | (a & h & ~b)) << 1) | (((h & ~b) | (a & h & b)) << 2) | ((h & b) << 3);
    const uint s = (c >> 3) & (a | b | h);   // no sign on zero: the negation would carry into the next byte
    return (v ^ ((s << 8) - s)) + s;
}
void mxfp4_part(uint g, uint n) {
    uint e[8];
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        e[j] = mxfp4_bytes(g_q[4 * n + j] & 0x0f0f0f0fu);
        e[4 + j] = mxfp4_bytes((g_q[4 * n + j] >> 4) & 0x0f0f0f0fu);
    }
    segment32(g + n / 2, n % 2, e, true, 0.5 * uintBitsToFloat(g_h[n]), 0.0);
}
// Groups of four 17-byte blocks (128 elements); the row must start on 4 bytes.
void row_mxfp4(RefU32 w, uint at, uint cols) {
    CHUNKED(17, 2, uvec2, 68, 2,
        [[unroll]] for (uint n = 0; n < 4; ++n) {
            const uint o = 17 * n;
            g_h[n] = bitfieldExtract(r[o / 4], int(8 * (o % 4)), 8) << 23;
            [[unroll]] for (uint j = 0; j < 4; ++j) {
                const uint q = o + 1 + 4 * j;
                const uint k = 8 * (q % 4);
                g_q[4 * n + j] = k == 0 ? r[q / 4] : (r[q / 4] >> k) | (r[min(q / 4 + 1, 16)] << ((32 - k) & 31));
            }
        }
        PARTS(4, mxfp4_part(g, n)))
}

// [4 words per 64 weights], then the scale of the row: weight = scale (code - 1.5).
void s2_part(uint g, uint n) {
    uint e[16];
    [[unroll]] for (uint k = 0; k < 4; ++k)
        [[unroll]] for (uint s = 0; s < 4; ++s) e[4 * k + s] = (g_q[4 * n + k] >> (2 * s)) & 0x03030303u;
    segment64(g + n, 0, e, false, g_f[0], -1.5);
}
void row_s2(RefU32 w, uint at, uint cols) {
    const float scale = uintBitsToFloat(w.v[(at + cols / 4) >> 2]);
    CHUNKED(8, 4, uvec4, 32, 2,
        g_f[0] = scale;
        [[unroll]] for (uint j = 0; j < 8; ++j) g_q[j] = r[j];
        PARTS(2, s2_part(g, n)))
}

void row_f32(RefU32 w, uint at, uint cols) {   // F32 activations only
    uint i = at >> 2;
    for (uint c = 0; c < cols; c += 64, i += 64) {
        float a[64];
        [[unroll]] for (uint k = 0; k < 64; ++k) a[k] = uintBitsToFloat(w.v[i + k]);
        [[unroll]] for (uint k = 0; k < 64; ++k)
            [[unroll]] for (uint v = 0; v < BATCH; ++v) g_sum[v] = fma(a[k], RefF(g_x).g[record(c / 64, v)].x[k], g_sum[v]);
    }
}

// Result in g_sum. `type` is a specialization constant, so one branch survives.
void row_dot(uint type, uint64_t weights, uint at, uint cols, uint64_t grid) {
    [[unroll]] for (uint v = 0; v < BATCH; ++v) g_sum[v] = 0.0;
    RefU32 w = RefU32(weights);
    if (type == T_Q1_0) row_q1_0(w, at, cols);
    else if (type == T_IQ1_S) row_iq1_s(w, at, cols, grid);
    else if (type == T_IQ1_M) row_iq1_m(w, at, cols, grid);
    else if (type == T_IQ2_XXS) row_iq2_xxs(w, at, cols, grid);
    else if (type == T_IQ2_XS) row_iq2_xs(w, at, cols, grid);
    else if (type == T_Q8_0) row_q8_0(w, at, cols);
    else if (type == T_Q5_K) row_q5_k(w, at, cols);
    else if (type == T_BF16) row_bf16(w, at, cols);
    else if (type == T_F32) row_f32(w, at, cols);
    else if (type == T_MXFP4) row_mxfp4(w, at, cols);
    else if (type == T_S2) row_s2(w, at, cols);
}
void bind_vectors(Job job) {
    g_x = job.x;
    g_nvec = job.nvec;
    [[unroll]] for (uint v = 0; v < BATCH; ++v) g_slot[v] = bitfieldExtract(job.slots, int(4 * v), 4);
}
