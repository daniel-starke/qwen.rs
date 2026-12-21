#version 450
#include "common.glsl"
// `gemm.glsl`'s products for NP positions, 1 to 8, on f32 activations
// (-DXF: stored as f16). f32 sums cannot overflow, and read the weights
// as fast as f16 ones do.
// A subgroup takes 4 rows, its lanes 16 bytes of each.
// Grid: x = rows / (4 SG), z = PARTS.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 2048;
layout(constant_id = 2) const uint NP = 1;
layout(constant_id = 3) const uint PARTS = 1;
#ifdef XF
#define XB H4
#else
#define XB V4
#endif
#ifdef RT
#define WB V4
#define PER 4u
#else
#define WB U4
#define PER 16u
#endif
layout(push_constant) uniform Pc { WB w; F1 rs; XB x; F1 ts; F1 y; uint rows; };

void main() {
    uint l = gl_SubgroupInvocationID;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    const uint nq = K / PER;
    vec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = vec4(0.0); }
    uint i0 = gl_WorkGroupID.z * (nq / PARTS);
    for (uint i = i0 + l; i < i0 + nq / PARTS; i += 32u) {
#ifdef RT
        vec4 q[4];
        [[unroll]] for (uint r = 0u; r < 4u; r++) { q[r] = w.v[(r0 + r) * nq + i]; }
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            vec4 xv = x.v[p * nq + i];
            [[unroll]] for (uint r = 0u; r < 4u; r++) { acc[p][r] = add_dot(acc[p][r], q[r], xv); }
        }
#else
        mat4 q[4];
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uvec4 b = w.v[(r0 + r) * nq + i];
            [[unroll]] for (uint j = 0u; j < 4u; j++) { q[r][j] = vec4(unpack8(int(b[j]))); }
        }
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                vec4 xv = vec4(x.v[(p * nq + i) * 4u + j]);
                [[unroll]] for (uint r = 0u; r < 4u; r++) { acc[p][r] = add_dot(acc[p][r], q[r][j], xv); }
            }
        }
#endif
    }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        vec4 s = subgroupAdd(acc[p]);
        if (l < 4u) {
            uint at = (p * PARTS + gl_WorkGroupID.z) * rows + r0 + l;
#ifdef RT
            y.v[at] = s[l];
#else
            y.v[at] = s[l] * rs.v[r0 + l];
#endif
        }
    }
}
