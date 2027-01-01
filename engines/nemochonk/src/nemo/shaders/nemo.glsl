#include "common.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefV4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OutV4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RefU2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OutU2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OutU32 { uint v[]; };
vec4 half4(uvec2 u) { return vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y)); }
uvec2 pack4(vec4 v) { return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }
const uint LIST = 2048;     // most positions an attention head reads
