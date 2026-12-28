#version 450
#include "../../../chat/src/shaders/common.glsl"
#extension GL_KHR_shader_subgroup_clustered : require
// The vision tower's projections `x` [n][3][16][64] f16 as `dit_att.glsl` takes them: `q`, `k`, `v`
// [16][all][64] f16, of which these are `n` rows. Queries and keys pass an RMS norm over the head, by
// `w` [2][64], and turn: channel j with j + 32, the first 16 of these pairs by the patch's row, the others
// by its column. `places` [n] has both, the row in the upper half, and `turns` [place][2][16] cosines and
// sines. The queries have the scores' 1 / sqrt(64) in them.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { H4 x; V4 w; U1 places; V4 turns; H4 q; H4 k; H4 v; uint all; };

void main() {
    uint t = gl_WorkGroupID.y, h = LANE / 16u, d = LANE % 16u, at = t * 768u + h * 16u;
    uint to = (h * all + t) * 16u + d;
    // the other channel of each pair, with the sign its sine has
    uint e = d < 8u ? d + 8u : d - 8u, j = d % 8u;
    uint p = places.v[t], c = (j < 4u ? p >> 16u : p & 0xFFFFu) * 8u + j % 4u;
    vec4 co = turns.v[c], si = turns.v[c + 4u];
    if (d < 8u) { si = -si; }
    [[unroll]] for (uint i = 0u; i < 2u; i++) {
        vec4 a = vec4(x.v[at + i * 256u + d]), b = vec4(x.v[at + i * 256u + e]);
        // (a head is one half of a subgroup)
        float r = inversesqrt(subgroupClusteredAdd(dot(a, a), 16u) / 64.0 + EPS);
        a = (a * w.v[i * 16u + d] * co + b * w.v[i * 16u + e] * si) * r;
        if (i == 0u) { q.v[to] = f16vec4(a * 0.125); } else { k.v[to] = f16vec4(a); }
    }
    v.v[to] = x.v[at + 512u + d];
}
