// Shared by every shader. All memory is reached through buffer device addresses: no descriptors.
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require

// Activation representations (specialization constant MODE). Must match Act in kernels.h.
const uint MODE_I8 = 0;          // int8, natural order
const uint MODE_F32 = 1;         // float, exact input
const uint MODE_F16 = 2;         // half, normalized per group of 64
const uint MODE_I8_PLANAR = 3;   // int8, order matching bit planes (Q1_0 only)

// One group of 64 consecutive elements of one vector. Group g of vector v is record g * nvec + v.
struct GroupI {      // 24 dwords: x ~ scale * a
    uint a[16];      // 4 int8 per dword
    float scale;
    float s32[2];    // sum of a over each half
    float s64;
    uint s8[4];      // 8 x int16: sum of a over each run of 8
};
struct GroupF {      // 76 dwords
    float x[64];
    float s8[8];
    float s32[2];
    float s64;
    float pad;
};
struct GroupH {      // 44 dwords: x ~ scale * h
    uint h[32];      // 2 half per dword
    float scale;
    float s32[2];
    float s64;
    float s8[8];
};

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer RefGrid { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OutF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefI { GroupI g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefF { GroupF g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefH { GroupH g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer OutI { GroupI g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer OutF { GroupF g[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer OutH { GroupH g[]; };

// Must match GpuJob in kernels.cpp.
struct Job {
    uint64_t w;         // weights (matvec) or gate weights (expert)
    uint64_t w2;        // up weights (expert)
    uint64_t x;         // activation records
    uint64_t y;         // matvec: floats [slot][row]; expert: activation records of the hidden vector
    uint row_bytes;
    uint row_bytes2;
    uint cols;
    uint rows;
    uint slots;         // 4 bits per slot: index of its vector in the activation buffer
    uint nvec;          // vectors interleaved in the activation buffer
    uint pad0, pad1;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer RefJob { Job v[]; };
