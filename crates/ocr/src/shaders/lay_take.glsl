#version 450
#include "../../../chat/src/shaders/common.glsl"
// Rows of `x` [][256] f32, with -DHALF f16: row t of `y` is row `from`[t], or zeros for none.
// Grid: x, y = rows, 32768 in x.
#ifdef HALF
#define R4 H4
#else
#define R4 V4
#endif
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { R4 x; U1 from; R4 y; uint n; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, i = LANE;
    if (t >= n) { return; }
    uint r = from.v[t];
    // (the memory behind a missing row's number is not the model's)
    vec4 v = r == ~0u ? vec4(0.0) : vec4(x.v[r * 64u + i]);
#ifdef HALF
    y.v[t * 64u + i] = f16vec4(v);
#else
    y.v[t * 64u + i] = v;
#endif
}
