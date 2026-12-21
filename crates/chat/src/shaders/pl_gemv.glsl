#version 450
#include "common.glsl"
#include "trellis.glsl"
// `pl_gemm.glsl`'s products for NP positions, 1 to 8, bit by bit the same: the sums are integers.
// A subgroup takes 4 rows, its lanes 32 weights of each.
// Grid: x = rows / (4 SG).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint NP = 1;
layout(constant_id = 3) const bool HALF = false;
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };

void main() {
    uint l = gl_SubgroupInvocationID, r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    const uint nq = K / 32u;
    ivec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = ivec4(0); }
    for (uint i = l; i < nq; i += 32u) {
        uvec4 xe[NP], xo[NP];
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            xe[p] = x.v[(p * nq + i) * 2u];
            xo[p] = x.v[(p * nq + i) * 2u + 1u];
        }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            // (a chain's last byte follows itself)
            uint at = (r0 + r) * nq + i;
            uvec4 v = w.v[at], n = w.v[i + 2u < nq ? at + 2u : at];
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                uint m = ((v[j] >> 4u) & 0x0F0F0F0Fu) | ((n[j] << 4u) & 0xF0F0F0F0u);
                int e = int(four(v[j], m)), o = int(four(m, n[j]));
                [[unroll]] for (uint p = 0u; p < NP; p++) {
                    acc[p][r] += dotPacked4x8EXT(e, int(xe[p][j])) + dotPacked4x8EXT(o, int(xo[p][j]));
                }
            }
        }
    }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        ivec4 s = subgroupAdd(acc[p]);
        if (l < 4u) {
            precise float o = float(s[l]) * rs.v[r0 + l];
            o = o * ts.v[p];
            uint at = p * rows + r0 + l;
            if (HALF) { H1(uvec2(y)).v[at] = float16_t(o); } else { y.v[at] = o; }
        }
    }
}
