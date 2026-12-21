#version 450
#include "common.glsl"
#include "dims.glsl"
// A hyper-connection's first step: every stream of `x` [n][4][2048]
// RMS-normalized, times `w` [4][2048], as f16, and the stream's part of the
// injection logits, `part` [n][4] (vec4: one value per stream injected into)
// from `inj` [4][4][2048], unless `last` (the final mixer has no injection).
// Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; V4 w; V4 inj; H4 o; V4 part; uint last; };
shared float ss[W4 / 32u];
shared vec4 ps[W4 / 32u];

void main() {
    uint t = gl_WorkGroupID.y, c = gl_WorkGroupID.x, i = LANE;
    uint at = (t * HC + c) * W4 + i;
    vec4 v = x.v[at];
    ss[gl_SubgroupID] = subgroupAdd(dot(v, v));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint g = 0u; g < W4 / 32u; g++) { s += ss[g]; }
    v *= inversesqrt(s / float(W) + EPS) * w.v[c * W4 + i];
    o.v[at] = f16vec4(v);
    if (last != 0u) { return; }
    vec4 p;
    [[unroll]] for (uint j = 0u; j < 4u; j++) { p[j] = dot(v, inj.v[(j * HC + c) * W4 + i]); }
    ps[gl_SubgroupID] = subgroupAdd(p);
    barrier();
    if (i == 0u) {
        p = vec4(0.0);
        [[unroll]] for (uint g = 0u; g < W4 / 32u; g++) { p += ps[g]; }
        part.v[t * HC + c] = p;
    }
}
