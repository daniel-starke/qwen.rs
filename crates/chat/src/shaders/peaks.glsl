#version 450
#include "common.glsl"
// Of each block of 512 logits `l` [n][4 words]: the largest, and the sum of e^(v - largest), to `to`
// [n][words / 128] in host memory, which then reads only the blocks that matter. A lane has four vec4
// of a block. Grid: x = blocks from the addresses on, y = rows.
layout(local_size_x = 32) in;
layout(push_constant) uniform Pc { V4 l; V2 to; uint words; };

void main() {
    uint b = gl_WorkGroupID.x, t = gl_WorkGroupID.y, i = gl_SubgroupInvocationID;
    vec4 v[4];
    float m = -1e30;
    [[unroll]] for (uint h = 0u; h < 4u; h++) {
        v[h] = l.v[t * words + b * 128u + h * 32u + i];
        m = max(m, max(max(v[h].x, v[h].y), max(v[h].z, v[h].w)));
    }
    m = subgroupMax(m);
    float s = 0.0;
    [[unroll]] for (uint h = 0u; h < 4u; h++) { s += dot(exp(v[h] - m), vec4(1.0)); }
    s = subgroupAdd(s);
    if (i == 0u) { to.v[t * (words / 128u) + b] = vec2(m, s); }
}
