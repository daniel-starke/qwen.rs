// What the products with cooperative matrices share (`pl_gemm.glsl`, `pl_gemm16.glsl`): a matrix `w` of rows
// of K weights in the trellis code and activations `x`, both by steps of 64 columns. A lane has 16 bytes of a
// row, the half h of its 32 for the step. TS, which they set: 16 bytes from one tile of shared memory to the next.
#define KS 32
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
const uint SPAN = K > 4096u ? 1u : K > 2048u ? 2u : K > 1024u ? 4u : 8u;
const uint STEPS = K / 64u;

// `pl_gemm.glsl`: where the codes of step s of row r are, as a row and a step. Behind the last step is what follows its codes in
// their chains: the first ones of the chain's next row, or themselves at its end.
uvec2 place(uint r, uint s) {
    if (s >= STEPS) {
        bool on = SPAN > 1u && (r / 16u + 1u) % SPAN != 0u;
        return on ? uvec2(r + 16u, 0u) : uvec2(r, STEPS - 1u);
    }
    return uvec2(r, s);
}
// 16 bytes of a step's activations, entry i: position t0 + i / 4, its even elements in the first two; and
// where they go, two tiles for 16 positions
uvec4 part(uint t0, uint s, uint i) {
    return x.v[(t0 + (i >> 2u)) * (K / 16u) + s * 4u + ((i & 1u) << 1u | (i & 2u) >> 1u)];
}
uint to(uint i) { return ((i >> 6u) * 2u + ((i & 3u) >> 1u)) * TS + ((i >> 2u) & 15u) * 2u + (i & 1u); }
