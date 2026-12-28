#version 450
#include "common.glsl"
#include "dims.glsl"
// Rows `x` [n][W] RMS-normalized, times `w` [W], to `y`. A lane has two vec4 of a row.
//   -DADD  added to `y`
//   -DEMB  `x` is f16, and there is no `w`
// Grid: y = positions.
layout(local_size_x_id = 0) in;
const uint SG = W4 / 64u;
#ifdef EMB
layout(push_constant) uniform Pc { H4 x; V4 w; V4 y; };
#else
layout(push_constant) uniform Pc { V4 x; V4 w; V4 y; };
#endif
shared float ss[SG];

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * W4;
#ifdef EMB
    vec4 a = vec4(x.v[at + i]), b = vec4(x.v[at + W4 / 2u + i]);
#else
    vec4 a = x.v[at + i], b = x.v[at + W4 / 2u + i];
#endif
    ss[gl_SubgroupID] = subgroupAdd(dot(a, a) + dot(b, b));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint j = 0u; j < SG; j++) { s += ss[j]; }
    s = inversesqrt(s / float(W) + EPS);
#if defined(EMB)
    y.v[at + i] = a * s;
    y.v[at + W4 / 2u + i] = b * s;
#elif defined(ADD)
    y.v[at + i] += a * s * w.v[i];
    y.v[at + W4 / 2u + i] += b * s * w.v[W4 / 2u + i];
#else
    y.v[at + i] = a * s * w.v[i];
    y.v[at + W4 / 2u + i] = b * s * w.v[W4 / 2u + i];
#endif
}
