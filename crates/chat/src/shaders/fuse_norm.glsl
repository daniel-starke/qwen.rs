#version 450
#include "common.glsl"
#include "dims.glsl"
// The MTP layer's two inputs, RMS-normalized and weighted: the embedding `e`
// [n][2048] f16 of the token after a position, by `we` [2048], to `eo` [n][2048];
// the position's streams `h` [n][4][2048], as one row, by `wh` [8192], to `ho`.
// Grid: x = 2 (embedding, streams), y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { H4 e; V4 we; V4 eo; V4 h; V4 wh; V4 ho; };
shared float ss[W4 / 32u];

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    bool emb = gl_WorkGroupID.x == 0u;
    vec4 v[HC];
    float s = 0.0;
    uint m = emb ? 1u : HC;
    for (uint c = 0u; c < m; c++) {
        v[c] = emb ? vec4(e.v[t * W4 + i]) : h.v[(t * HC + c) * W4 + i];
        s += dot(v[c], v[c]);
    }
    ss[gl_SubgroupID] = subgroupAdd(s);
    barrier();
    s = 0.0;
    [[unroll]] for (uint g = 0u; g < W4 / 32u; g++) { s += ss[g]; }
    float r = inversesqrt(s / float(m * W) + EPS);
    for (uint c = 0u; c < m; c++) {
        if (emb) {
            eo.v[t * W4 + i] = v[c] * r * we.v[i];
        } else {
            ho.v[(t * HC + c) * W4 + i] = v[c] * r * wh.v[c * W4 + i];
        }
    }
}
