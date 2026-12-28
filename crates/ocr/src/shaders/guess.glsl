#version 450
#extension GL_KHR_shader_subgroup_clustered : require
#include "../../../chat/src/shaders/common.glsl"
#include "tile.glsl"
// The token that a draft is, from what `few.glsl` makes of the sums of each 4 elements of a state and of the
// head's rows: nearly the logits `x` [n][N] f16, for a quarter of the bytes. Each 8 lanes take the best of
// their tokens by these, and the exact logits of these 32, by the head `w` [N][1536] f16 in tiles and the states
// `h` [][1536] f16 in tiles, say which one it is: `y` [n] as `pick.glsl` writes it. The best token is hardly
// ever missed, and a wrong draft costs no more than itself.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint N = 59392;
layout(push_constant) uniform Pc { H4 x; H4 w; H4 h; V2U y; };
// lanes that take one token together, and the vectors of a row for each of them
const uint SHARE = 8u, PART = 384u / SHARE;
shared vec2 best[8];
shared uint id[8];

void main() {
    uint l = LANE, t = gl_WorkGroupID.y, at = t * (N / 4u), own = 0u;
    float top = -3e38;
    for (uint i = l; i < N / 4u; i += 256u) {
        vec4 v = vec4(x.v[at + i]);
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            if (v[c] > top) { top = v[c]; own = i * 4u + c; }
        }
    }
    // (the lanes that share a token take a part of its row each)
    float m = subgroupClusteredMax(top, SHARE);
    own = subgroupClusteredMin(top == m ? own : ~0u, SHARE);
    vec4 a[PART], b[PART];
    [[unroll]] for (uint j = 0u; j < PART; j++) {
        uint i = l % SHARE * PART + j;
        a[j] = vec4(w.v[TILED(own, i, 384u)]);
        b[j] = vec4(h.v[TILED(t, i, 384u)]);
    }
    top = 0.0;
    [[unroll]] for (uint j = 0u; j < PART; j++) { top += dot(a[j], b[j]); }
    top = subgroupClusteredAdd(top, SHARE);
    m = subgroupMax(top);
    own = subgroupMin(top == m ? own : ~0u);
    if (gl_SubgroupInvocationID == 0u) { best[gl_SubgroupID].x = m; id[gl_SubgroupID] = own; }
    barrier();
    if (l > 0u) { return; }
    m = best[0].x;
    own = id[0];
    [[unroll]] for (uint g = 1u; g < 8u; g++) {
        if (best[g].x > m || (best[g].x == m && id[g] < own)) { m = best[g].x; own = id[g]; }
    }
    y.v[t] = uvec2(own, floatBitsToUint(m));
}
