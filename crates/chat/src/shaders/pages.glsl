// The 27B's keys and values: pages of PG positions of one layer, wherever they are. A page is
//   keys [HK][PG][256], values [HK][PG][256] int8, the keys' scales [HK][PG] f32, the values'.
// A row of 256 is its int8 times its scale. `Tab`: the address of every page of a layer.
// Expects HK.
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab { uint64_t v[]; };
const uint PG = 4096u;
const uint VALS = HK * PG * 256u, SCALES = 2u * VALS, ROWS = HK * PG;
