#version 450
#include "common.glsl"
// C[i][j] (=, -=, +=) sum_t A[i][t] B[j][t] for i < m, j < n, t < k, rows `ld*` floats apart.
// `mode`: 1 subtract from C, 2 B is read transposed (B[t][j]), 4 only the tiles that reach C's
// lower triangle, 8 add to C, 16 A is read transposed, 32 B's elements squared. B is
// bf16 with BF.
// A workgroup computes 128 x 64 elements, an invocation 4 x 8 of them.
// Grid: ceil(m / 128), ceil(n / 64).
#define BM 128u
#define BN 64u
#define BK 32u
layout(local_size_x = 256) in;
layout(constant_id = 0) const bool BF = false;
layout(push_constant) uniform Pc {
    F1 a; F1 b; F1 c;
    uint lda; uint ldb; uint ldc;
    uint m; uint n; uint k; uint mode;
};

shared vec4 sa[BK][BM / 4u];
shared vec4 sb[BK][BN / 4u];

void main() {
    uint tid = LANE, rg = tid & 31u, cg = tid >> 5u;
    uint i0 = gl_WorkGroupID.x * BM, j0 = gl_WorkGroupID.y * BN;
    if ((mode & 4u) != 0u && j0 >= i0 + BM) { return; }
    bool tb = (mode & 2u) != 0u, ta = (mode & 16u) != 0u, sq = (mode & 32u) != 0u;
    vec4 acc[4][2];
    [[unroll]] for (uint r = 0u; r < 4u; r++) { acc[r][0] = vec4(0.0); acc[r][1] = vec4(0.0); }
    for (uint k0 = 0u; k0 < k; k0 += BK) {
        barrier();
        [[unroll]] for (uint l = 0u; l < 16u; l++) {
            uint x = tid + l * 256u;
            uint t = ta ? x >> 7u : x & 31u, r = ta ? x & 127u : x >> 5u;
            float v = 0.0;
            if (i0 + r < m && k0 + t < k) {
                v = ta ? a.v[(k0 + t) * lda + i0 + r] : a.v[(i0 + r) * lda + k0 + t];
            }
            sa[t][r >> 2u][r & 3u] = v;
        }
        [[unroll]] for (uint l = 0u; l < 8u; l++) {
            uint x = tid + l * 256u;
            uint t = tb ? x >> 6u : x & 31u, r = tb ? x & 63u : x >> 5u;
            float v = 0.0;
            if (j0 + r < n && k0 + t < k) {
                uint at = tb ? (k0 + t) * ldb + j0 + r : (j0 + r) * ldb + k0 + t;
                v = BF ? bf16(S1(uvec2(b)).v[at]) : b.v[at];
            }
            sb[t][r >> 2u][r & 3u] = sq ? v * v : v;
        }
        barrier();
        [[unroll]] for (uint t = 0u; t < BK; t++) {
            vec4 av = sa[t][rg], b0 = sb[t][2u * cg], b1 = sb[t][2u * cg + 1u];
            [[unroll]] for (uint r = 0u; r < 4u; r++) {
                acc[r][0] = fma(vec4(av[r]), b0, acc[r][0]);
                acc[r][1] = fma(vec4(av[r]), b1, acc[r][1]);
            }
        }
    }
    [[unroll]] for (uint r = 0u; r < 4u; r++) {
        uint i = i0 + rg * 4u + r;
        if (i >= m) { break; }
        [[unroll]] for (uint t = 0u; t < 8u; t++) {
            uint j = j0 + cg * 8u + t;
            if (j >= n) { break; }
            float v = acc[r][t >> 2u][t & 3u];
            uint at = i * ldc + j;
            if ((mode & 1u) != 0u) { v = c.v[at] - v; }
            if ((mode & 8u) != 0u) { v = c.v[at] + v; }
            c.v[at] = v;
        }
    }
}
