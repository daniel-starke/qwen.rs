#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
// The decoder's projections `x` [n][16][128] f16 of a call's rows (`slots.glsl`): 8 heads of queries, 4 of keys, 4 of
// values. Queries and keys pass an RMS norm over the head, by `w` [2][128], and turn: channel j with j + 64, by the
// token's place, from `turns` [place][2][64]. Keys and values go to the slot in `own`, the queries to `q` [n][8][128]
// with the scores' 1 / sqrt(128) in them.
// Grid: x = 2, y = rows.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { H4 x; V4 w; U4 info; V4 turns; H4 q; H4 own; uint layer; };

void main() {
    uint t = gl_WorkGroupID.y, part = gl_WorkGroupID.x, h = gl_SubgroupID, d = gl_SubgroupInvocationID;
    uvec4 at = info.v[t];
    if (at.z == 0u) { return; }
    uint from = (t * 2u + part) * 256u + h * 32u;
    vec4 a = vec4(x.v[from + d]);
    if (part == 0u || h < 4u) {
        float r = inversesqrt(subgroupAdd(dot(a, a)) / 128.0 + EPS);
        a *= w.v[part * 32u + d];
        // the other channel of each pair, with the sign its sine has
        uint e = d ^ 16u, c = at.y * 32u + d % 16u;
        vec4 b = vec4(x.v[from + e]) * w.v[part * 32u + e], si = turns.v[c + 16u];
        a = (a * turns.v[c] + b * (d < 16u ? -si : si)) * r;
    }
    if (part == 0u) {
        q.v[(t * 8u + h) * 32u + d] = f16vec4(a * 0.0883883476);
    } else {
        own.v[((OWN(at.x, layer) + h) * LONG + at.y) * 32u + d] = f16vec4(a);
    }
}
