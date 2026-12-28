#version 450
#include "../../../chat/src/shaders/common.glsl"
// Rows `x` [n][256] f32 as f16.
// Grid: x, y = rows, 32768 in x.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; H4 y; uint n; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
    if (t < n) { y.v[t * 64u + LANE] = f16vec4(x.v[t * 64u + LANE]); }
}
