#version 450
#include "../../../chat/src/shaders/common.glsl"
// `y` = silu(`x`), `n` rows of 256 f16.
// Grid: x, y = rows, 32768 in x.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { H4 x; H4 y; uint n; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, i = t * 64u + LANE;
    if (t >= n) { return; }
    vec4 a = vec4(x.v[i]);
    y.v[i] = f16vec4(a / (1.0 + exp(-a)));
}
