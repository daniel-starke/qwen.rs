#version 450
#include "common.glsl"
#extension GL_EXT_integer_dot_product : require
// The products of a matrix of few rows of W int8 weights for NP positions, 1 to 16, the same bit by
// bit as `gemm.glsl`'s: the sums are integers. A workgroup takes 4 rows, a lane 16 weights of each.
// Grid: x = rows / 4.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint NP = 1;
const uint NQ = gl_WorkGroupSize.x, SG = NQ / 32u;
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };
shared ivec4 part[SG * NP];

void main() {
    uint r0 = gl_WorkGroupID.x * 4u, i = LANE;
    uvec4 v[4];
    [[unroll]] for (uint r = 0u; r < 4u; r++) { v[r] = w.v[(r0 + r) * NQ + i]; }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        uvec4 a = x.v[p * NQ + i];
        ivec4 s = ivec4(0);
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            [[unroll]] for (uint j = 0u; j < 4u; j++) { s[r] += dotPacked4x8EXT(int(v[r][j]), int(a[j])); }
        }
        s = subgroupAdd(s);
        if (gl_SubgroupInvocationID == 0u) { part[p * SG + gl_SubgroupID] = s; }
    }
    barrier();
    if (i < 4u * NP) {
        uint p = i / 4u, r = i % 4u;
        int s = 0;
        [[unroll]] for (uint j = 0u; j < SG; j++) { s += part[p * SG + j][r]; }
        precise float o = float(s) * rs.v[r0 + r];
        o = o * ts.v[p];
        y.v[p * rows + r0 + r] = o;
    }
}
