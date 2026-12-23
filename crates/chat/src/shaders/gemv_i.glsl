#version 450
#include "common.glsl"
#extension GL_EXT_integer_dot_product : require
// `gemm.glsl`'s products of int8 weights and int8 activations for NP positions, 1 to 8. The sums are
// integers, so a position's results do not depend on the call's size.
// A subgroup takes 4 rows, its lanes 16 bytes of each.
// Grid: x = rows / (4 SG).
// -DMANY: up to 4 matrices on the same activations, matrix j from workgroup `part[j]` & 0xFFFF on
// with `part[j]` >> 16 rows (0: none).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 2048;
layout(constant_id = 2) const uint NP = 1;
#ifdef MANY
struct M { uvec2 w; uvec2 rs; uvec2 y; };
layout(push_constant) uniform Pc { U4 x; F1 ts; M m[4]; uint part[4]; };
#else
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };
#endif

void main() {
    uint l = gl_SubgroupInvocationID;
#ifdef MANY
    uint wg = gl_WorkGroupID.x, j = 0u;
    [[unroll]] for (uint k = 1u; k < 4u; k++) {
        if (part[k] >> 16u != 0u && wg >= (part[k] & 0xFFFFu)) { j = k; }
    }
    U4 w = U4(m[j].w);
    F1 rs = F1(m[j].rs), y = F1(m[j].y);
    uint rows = part[j] >> 16u;
    wg -= part[j] & 0xFFFFu;
#else
    uint wg = gl_WorkGroupID.x;
#endif
    uint r0 = (wg * gl_NumSubgroups + gl_SubgroupID) * 4u;
    const uint nq = K / 16u;
    ivec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = ivec4(0); }
    for (uint i = l; i < nq; i += 32u) {
        uvec4 q[4];
        [[unroll]] for (uint r = 0u; r < 4u; r++) { q[r] = w.v[(r0 + r) * nq + i]; }
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            uvec4 xv = x.v[p * nq + i];
            [[unroll]] for (uint r = 0u; r < 4u; r++) {
                [[unroll]] for (uint j = 0u; j < 4u; j++) { acc[p][r] += dotPacked4x8EXT(int(q[r][j]), int(xv[j])); }
            }
        }
    }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        ivec4 s = subgroupAdd(acc[p]);
        if (l < 4u) {
            precise float o = float(s[l]) * rs.v[r0 + l];
            o = o * ts.v[p];
            y.v[p * rows + r0 + l] = o;
        }
    }
}
