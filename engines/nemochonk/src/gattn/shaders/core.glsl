// Attention over up to 704 rows per position: 128 of the window, 64 extra ones, 512 selected groups.
// `rows` counts the slots in use; the slots of the missing rows hold zeros and get no weight.
#include "attn.glsl"
layout(local_size_x = 64) in;
layout(push_constant, scalar) uniform Push {
    uint64_t q, rope, sink, ring, ranges, extra, groups, ids, counts, o, rows_at, weights;
    uint ring_rows, extra_rows, slots, sel_first;        // sel_first: slot of the first selected group
} pc;
const uint HEADS = 8;                                    // heads computed together
const uint MAX_SLOTS = 704;
// The rows are kept twice: [pos][slot][512], and [pos][slot / 64][512][slot % 64] so that both products
// read consecutive memory. The second copy makes the scores four times faster.
const uint ROWS_BYTES = 8 * MAX_SLOTS * 2048;
