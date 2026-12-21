#version 450
#include "common.glsl"
#include "dims.glsl"
// The MTP layer's streams `x` [n][4][2048]: the projected embedding `e` [n][2048]
// added to each projected stream `h` [n][4][2048]. `x` may be `h`.
// Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; V4 h; V4 e; };

void main() {
    uint t = gl_WorkGroupID.y, i = gl_LocalInvocationID.x;
    uint at = (t * HC + gl_WorkGroupID.x) * W4 + i;
    x.v[at] = h.v[at] + e.v[t * W4 + i];
}
