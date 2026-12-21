#version 450
#include "common.glsl"
#include "trellis.glsl"
#include "dense_t.glsl"
// `gemv.glsl`'s products for a dense matrix in the trellis code, one or two codes a weight:
//   y[p][r] = rs[r] sum_k (a[r][k] + r2[r] b[r][k]) x[p][k].
// -DXF: the activations are stored as f16.
// A row is followed by the one 16 further on in a block of 16 SPAN rows, the block's last 16
// rows by themselves. What follows is loaded once more: it is in the cache.
// The results are for the rows from `first` on, of the matrix' `all`.
// Grid: x = rows / (4 SG), z = PARTS.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 2560;
layout(constant_id = 2) const uint NP = 1;
layout(constant_id = 3) const uint PARTS = 1;
layout(constant_id = 4) const uint CODES = 2;
layout(constant_id = 5) const uint SPAN = 4;
#ifdef XF
#define XB H4
#else
#define XB V4
#endif
layout(push_constant) uniform Pc { U4 w; F1 rs; XB x; F1 ts; F1 y; U4 w2; F1 r2; uint rows; uint first; uint all; };

void main() {
    uint l = gl_SubgroupInvocationID;
    uint at_row = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u, r0 = first + at_row;
    const uint nq = K / 32u;
    vec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = vec4(0.0); }
    float fine[4];
    [[unroll]] for (uint r = 0u; r < 4u; r++) { fine[r] = CODES == 2u ? r2.v[r0 + r] : 0.0; }
    uint i0 = gl_WorkGroupID.z * (nq / PARTS);
    for (uint i = i0 + l; i < i0 + nq / PARTS; i += 32u) {
        vec4 q[4][8];
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uint at = (r0 + r) * nq + i, to = follow_at(r0 + r, i, nq, SPAN, all);
            levels_of(w.v[at], w.v[to], q[r]);
            if (CODES == 2u) {
                vec4 b[8];
                levels_of(w2.v[at], w2.v[to], b);
                add_code(q[r], b, fine[r]);
            }
        }
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            [[unroll]] for (uint j = 0u; j < 8u; j++) {
                vec4 xv = vec4(x.v[(p * nq + i) * 8u + j]);
                [[unroll]] for (uint r = 0u; r < 4u; r++) { acc[p][r] = add_dot(acc[p][r], q[r][j], xv); }
            }
        }
    }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        vec4 s = subgroupAdd(acc[p]);
        if (l < 4u) { y.v[(p * PARTS + gl_WorkGroupID.z) * rows + at_row + l] = s[l] * rs.v[r0 + l]; }
    }
}
