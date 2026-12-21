#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
// Every position's weighted sum `y` [n][2048] of its 8 experts' outputs, rows
// `row` [n][8] of `d`. Grid: x = halves of the columns, y = positions.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { H4 d; U1 row; Picks pick; V4 y; };

void main() {
    uint t = gl_WorkGroupID.y, i = gl_WorkGroupID.x * (W4 / 2u) + gl_LocalInvocationID.x;
    vec4 s = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < TOPK; k++) {
        uint c = t * TOPK + k;
        s += pick.v[c].w * vec4(d.v[row.v[c] * W4 + i]);
    }
    y.v[t * W4 + i] = s;
}
