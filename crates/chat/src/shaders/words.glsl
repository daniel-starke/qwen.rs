// Matrices of weights in the trellis code from the registers of their lanes. Of a matrix of 16 rows x 32 bytes a
// lane has 4 bytes side by side in two rows, 8 apart, and in each those 16 further on (`matbench shapes`). So it
// loads the words with the codes of just these, decodes them in words, and only puts the bytes together.
// Expects AM, such a matrix of int8, and `trellis.glsl`.

// The first of its rows and of its words in a row
#define ROW_OF (gl_SubgroupInvocationID >> 2u)
#define WORD_OF (gl_SubgroupInvocationID & 3u)
// The lane's words, of which c.v[a] is the first, in rows of `row` words. (Where that is every kernel writes out:
// the driver orders the loads by it, and `pl_gemm.glsl` was 9 % slower with the sum in here.)
uvec4 words(U1 c, uint a, uint row) {
    uint b = a + 8u * row;
    return uvec4(c.v[a], c.v[a + 4u], c.v[b], c.v[b + 4u]);
}
// (by shifts: of `unpack8` the driver makes a third more instructions)
AM made(uvec4 v) {
    AM m;
    [[unroll]] for (uint j = 0u; j < 16u; j++) { m[j] = int8_t(v[j / 4u] >> (8u * (j % 4u))); }
    return m;
}
