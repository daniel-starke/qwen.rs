// What `recur_inv.glsl` makes of a value head's block of 16 positions, and where, in 16 bits: N and T [16][16] f16 by
// columns, then for each position the product of the g up to it and of those behind it [16][2] f32.
const uint AT_N = 0u, AT_T = 256u, AT_G = 512u, BLOCK = 576u;
