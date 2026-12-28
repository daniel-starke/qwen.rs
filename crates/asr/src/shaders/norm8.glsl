#version 450
#include "../../../chat/src/shaders/common.glsl"
// The residual `x` [n][1280] f16 through an RMS norm by `w` to int8 rows `o` and their scales `ts` [n]; with -DHALF to
// f16 rows.
// Grid: y = rows.
#define NL 320u
layout(local_size_x = 320) in;
#ifdef HALF
layout(push_constant) uniform Pc { H4 x; V4 w; H4 o; };
#else
layout(push_constant) uniform Pc { H4 x; V4 w; U1 o; F1 ts; };
#endif
#include "rows8.glsl"

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    vec4 a = vec4(x.v[t * NL + i]), b = a * w.v[i];
    // (the scale of the rounded row does not know the norm yet, which is a factor)
    vec2 v = over_all(dot(a, a), largest(b));
    float unit = inversesqrt(v.x / 1280.0 + EPS);
#ifdef HALF
    o.v[t * NL + i] = f16vec4(b * unit);
#else
    float top = max(v.y, 1e-30);
    o.v[t * NL + i] = four(b * (127.0 / top));
    if (i == 0u) { ts.v[t] = top * unit / 127.0; }
#endif
}
