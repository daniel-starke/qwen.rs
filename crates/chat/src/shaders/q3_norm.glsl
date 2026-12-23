#version 450
#include "common.glsl"
#include "dims.glsl"
// Rows `x` [n][W] RMS-normalized, times `w` [W], as int8 with a scale per block of 256: the input of
// a matrix that is not in the transform's basis. A lane has two vec4 of a row, two subgroups a block.
// Grid: y = positions.
layout(local_size_x_id = 0) in;
const uint SG = W4 / 64u, NB = W / 256u;
layout(push_constant) uniform Pc { V4 x; V4 w; U1 q; F1 ts; };
shared float ss[2u * SG];

void main() {
    uint i = LANE, t = gl_WorkGroupID.y, at = t * W4, g = gl_SubgroupID;
    vec4 v[2];
    [[unroll]] for (uint h = 0u; h < 2u; h++) { v[h] = x.v[at + h * (W4 / 2u) + i]; }
    ss[g] = subgroupAdd(dot(v[0], v[0]) + dot(v[1], v[1]));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint j = 0u; j < SG; j++) { s += ss[j]; }
    s = inversesqrt(s / float(W) + EPS);
    barrier();
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        v[h] *= s * w.v[h * (W4 / 2u) + i];
        vec4 a = abs(v[h]);
        ss[h * SG + g] = subgroupMax(max(max(a.x, a.y), max(a.z, a.w)));
    }
    barrier();
    [[unroll]] for (uint h = 0u; h < 2u; h++) {
        float m = max(max(ss[h * SG + (g & ~1u)], ss[h * SG + (g | 1u)]), 1e-20);
        if (g % 2u == 0u && gl_SubgroupInvocationID == 0u) { ts.v[t * NB + h * (NB / 2u) + g / 2u] = m / 127.0; }
        q.v[at + h * (W4 / 2u) + i] = pack32(i8vec4(roundEven(v[h] * (127.0 / m))));
    }
}
