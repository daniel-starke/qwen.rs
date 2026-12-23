// What `delta_block.glsl` makes of a head's block of 16 positions, f16 but for G, and where: -W and X
// [16][128], U [128][16], the block's values by columns [128][16], N and Y [16][16], G f32.
const uint AT_W = 0u, AT_X = 2048u, AT_U = 4096u, AT_V = 6144u, AT_N = 8192u, AT_Y = 8448u, AT_G = 8704u;
const uint BLOCK = 8832u;
