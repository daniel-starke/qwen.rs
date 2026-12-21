#version 450
#include "common.glsl"
#include "dims.glsl"
// The streams before the first layer: every position's token embedding `e`
// [n][2048] in each of them. Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; H4 e; };

void main() {
    uint t = gl_WorkGroupID.y, i = gl_LocalInvocationID.x;
    x.v[(t * HC + gl_WorkGroupID.x) * W4 + i] = vec4(e.v[t * W4 + i]);
}
