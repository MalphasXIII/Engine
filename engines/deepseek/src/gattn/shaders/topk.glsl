// Exact selection of the k largest keys, ties to the lowest index, result in ascending index order.
//   4 times (histogram of one byte, choice of the byte that holds the k-th key), then count, scan, write.
// Per position: words 0..255 histogram, 256 threshold prefix, 257 rank left (at the end: equal keys to take), 258 no threshold.
#include "attn.glsl"
layout(local_size_x = 64) in;
layout(push_constant, scalar) uniform Push {
    uint64_t keys, state, chunks, ids, counts, blocks;
    uint n, stride, k, pass, id_stride, block_size;      // blocks != 0: index r stands for group blocks[r / block_size] * block_size + ...
} pc;
const uint STATE = 260, PER_LANE = 16, CHUNK = 64 * PER_LANE;
