// Writes one activation group. Every invocation of a 64-wide subgroup holds one element.
// int8: scale = max|x| / 127 per group of 64, a = round to nearest even(x / scale). eng_quant uses
// the same rule on groups of 128, so CPU and GPU results differ within the approximation.
void emit_group(uint mode, uint64_t dst, uint rec, float x) {
    const uint i = gl_SubgroupInvocationID;
    if (mode == MODE_F32) {
        const float s8 = subgroupClusteredAdd(x, 8), s32 = subgroupClusteredAdd(x, 32), s64 = subgroupAdd(x);
        OutF o = OutF(dst);
        o.g[rec].x[i] = x;
        if (i % 8 == 0) o.g[rec].s8[i / 8] = s8;
        if (i % 32 == 0) o.g[rec].s32[i / 32] = s32;
        if (i == 0) o.g[rec].s64 = s64;
        return;
    }
    const float peak = subgroupMax(abs(x));
    if (mode == MODE_F16) {
        const float16_t h = peak > 0.0 ? float16_t(x / peak) : float16_t(0.0);
        const float hf = float(h);
        const float s8 = subgroupClusteredAdd(hf, 8), s32 = subgroupClusteredAdd(hf, 32), s64 = subgroupAdd(hf);
        const uint word = subgroupClusteredOr(uint(float16BitsToUint16(h)) << (16 * (i % 2)), 2);
        OutH o = OutH(dst);
        if (i % 2 == 0) o.g[rec].h[i / 2] = word;
        if (i % 8 == 0) o.g[rec].s8[i / 8] = s8;
        if (i % 32 == 0) o.g[rec].s32[i / 32] = s32;
        if (i == 0) { o.g[rec].scale = peak; o.g[rec].s64 = s64; }
        return;
    }
    const float scale = peak / 127.0;
    const int a = scale > 0.0 ? clamp(int(roundEven(x / scale)), -127, 127) : 0;
    const int s8 = subgroupClusteredAdd(a, 8);
    OutI o = OutI(dst);
    if (mode == MODE_I8) {
        const uint word = subgroupClusteredOr((uint(a) & 255u) << (8 * (i % 4)), 4);
        if (i % 4 == 0) o.g[rec].a[i / 4] = word;
    } else {
        // Dword k of each half (k = 0..7) holds elements k, k+8, k+16, k+24.
        const uint k = i % 8, half32 = i / 32, lane = (i % 32) / 8;
        uint word = 0;
        [[unroll]] for (uint q = 0; q < 8; ++q) {
            const uint part = subgroupClusteredOr(k == q ? (uint(a) & 255u) << (8 * lane) : 0u, 32);
            if (q == k) word = part;
        }
        if (lane == 0) o.g[rec].a[half32 * 8 + k] = word;
    }
    const uint pair8 = subgroupClusteredOr((i % 8 == 0) ? (uint(s8) & 0xffffu) << (16 * ((i / 8) % 2)) : 0u, 16);
    const float s32 = float(subgroupClusteredAdd(a, 32)), s64 = float(subgroupAdd(a));
    if (i % 16 == 0) o.g[rec].s8[i / 16] = pair8;
    if (i % 32 == 0) o.g[rec].s32[i / 32] = s32;
    if (i == 0) { o.g[rec].scale = scale; o.g[rec].s64 = s64; }
}
