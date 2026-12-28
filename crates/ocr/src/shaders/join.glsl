#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "tile.glsl"
// What the MTP layer starts from: the embedding of the token behind a position and the state at it, each
// through an RMS norm of its own, by `we` and `wh`, side by side in `y` [n][2][1536] f16.
//   MANY  position t: the embedding `e` [n][1536] f32 of row t + 1, the state `h` [n][1536] f16 of row t
//   else  row t: the token `ids`[`from`[t].x] of the table `e` [tokens][1536] f16, the state of row `from`[t].y;
//         the states and `y` in tiles (`tile.glsl`)
// Grid: y = rows.
layout(local_size_x = 384) in;
layout(constant_id = 0) const bool MANY = false;
layout(push_constant) uniform Pc { V4 e; V4 we; H4 h; V4 wh; H4 y; V2U ids; V2U from; };
shared vec2 part[12];

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    uvec2 at = MANY ? uvec2(t + 1u, t) : from.v[t];
    vec4 a = MANY ? e.v[at.x * 384u + i] : vec4(H4(uvec2(e)).v[ids.v[at.x].x * 384u + i]);
    vec4 b = vec4(h.v[MANY ? at.y * 384u + i : TILED(at.y, i, 384u)]);
    vec2 q = subgroupAdd(vec2(dot(a, a), dot(b, b)));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = q; }
    barrier();
    q = vec2(0.0);
    [[unroll]] for (uint g = 0u; g < 12u; g++) { q += part[g]; }
    q = inversesqrt(q / 1536.0 + EPS);
    y.v[MANY ? t * 768u + i : TILED(t, i, 768u)] = f16vec4(a * q.x * we.v[i]);
    y.v[MANY ? t * 768u + 384u + i : TILED(t, 384u + i, 768u)] = f16vec4(b * q.y * wh.v[i]);
}
