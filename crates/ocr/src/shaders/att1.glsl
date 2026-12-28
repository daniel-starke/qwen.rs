#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "tile.glsl"
// The attention of a few rows, second step: the sums of the pages (`att0.glsl`) to the means `o`
// [row][16][128] f16 in tiles (`tile.glsl`). `info` [row] has the first of its group's tasks, their number, and the row's place in
// the group.
// Grid: x = 4, y = rows.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { V4 sums; V2 tops; U4 info; H4 o; };

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x * 4u + gl_SubgroupID, d = gl_SubgroupInvocationID;
    uvec4 g = info.v[t];
    // (a row without a token has no task)
    uint row = h / 2u * 16u + (h & 1u) * 8u + g.z;
    float top = -1e30;
    for (uint i = 0u; i < g.y; i++) { top = max(top, tops.v[(g.x + i) * 128u + row].x); }
    precise vec4 a = vec4(0.0);
    precise float n = 0.0;
    for (uint i = 0u; i < g.y; i++) {
        uint at = (g.x + i) * 128u + row;
        vec2 p = tops.v[at];
        // (a page of which the row sees nothing has no weights)
        float w = p.y > 0.0 ? exp(p.x - top) : 0.0;
        n += p.y * w;
        a += sums.v[at * 32u + d] * w;
    }
    o.v[TILED(t, h * 32u + d, 512u)] = f16vec4(n > 0.0 ? a / n : vec4(0.0));
}
