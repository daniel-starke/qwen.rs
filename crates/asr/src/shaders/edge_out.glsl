#version 450
#include "../../../chat/src/shaders/common.glsl"
// The logits of a word that begins and of one that ends at each frame: `y` [n] by `w` [2][256] and `b` [2] from `x`
// [n][256] f32.
// Grid: y = rows.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; V4 w; V2 b; V2 y; };
shared vec2 part[2];

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    vec4 a = x.v[t * 64u + i];
    vec2 s = subgroupAdd(vec2(dot(a, w.v[i]), dot(a, w.v[64u + i])));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = s; }
    barrier();
    if (i == 0u) { y.v[t] = part[0] + part[1] + b.v[0]; }
}
