#version 450
#include "common.glsl"
#include "dims.glsl"
// Rows `x` [n][W] RMS-normalized, times `w` [W], to `y`. A lane has two vec4 of a row.
// Grid: y = positions.
layout(local_size_x_id = 0) in;
const uint SG = W4 / 64u;
layout(push_constant) uniform Pc { V4 x; V4 w; V4 y; };
shared float ss[SG];

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * W4;
    vec4 a = x.v[at + i], b = x.v[at + W4 / 2u + i];
    ss[gl_SubgroupID] = subgroupAdd(dot(a, a) + dot(b, b));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint j = 0u; j < SG; j++) { s += ss[j]; }
    s = inversesqrt(s / float(W) + EPS);
    y.v[at + i] = a * s * w.v[i];
    y.v[at + W4 / 2u + i] = b * s * w.v[W4 / 2u + i];
}
