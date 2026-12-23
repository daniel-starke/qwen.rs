// The 27B's keys and values: pages of PG positions of one layer, wherever they are. A page is
//   keys [HK][PG][256], values [HK][PG / 64][256][64] int8, the keys' scales [HK][PG] f32, the values'.
// A row of 256 is its int8 times its scale. The values lie in blocks of 64 rows, side by side by row:
// so a cooperative matrix takes a tile of them in words, where rows of 256 would be a load a byte. `Tab`: the address of every page of a layer.
// Expects HK.
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab { uint64_t v[]; };
const uint PG = 4096u;
const uint VALS = HK * PG * 256u, SCALES = 2u * VALS, ROWS = HK * PG;

// Where column `c` of the values in row `r` is, and that of the first row of tile `t` of 16 (by which the
// compiler sees that words can be loaded).
uint value_at(uint r, uint c) { return (r / 64u * 256u + c) * 64u + r % 64u; }
uint values_at(uint t, uint c) { return (t / 4u * 256u + c) * 64u + t % 4u * 16u; }
