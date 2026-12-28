#version 450
#include "../../../chat/src/shaders/common.glsl"
// Rows `x` [n][K] f16 as int8 `o` and their scales `ts` [n].
// Grid: y = rows.
#define NL 320u
layout(local_size_x = 320) in;
layout(constant_id = 0) const uint K = 3840;
layout(push_constant) uniform Pc { H4 x; U1 o; F1 ts; };
#include "rows8.glsl"
const uint PARTS = K / 4u / NL;

void main() {
    uint t = gl_WorkGroupID.y, at = t * K / 4u + LANE;
    vec4 a[PARTS];
    float top = 1e-30;
    [[unroll]] for (uint p = 0u; p < PARTS; p++) {
        a[p] = vec4(x.v[at + p * NL]);
        top = max(top, largest(a[p]));
    }
    top = over_all(0.0, top).y;
    [[unroll]] for (uint p = 0u; p < PARTS; p++) { o.v[at + p * NL] = four(a[p] * (127.0 / top)); }
    if (LANE == 0u) { ts.v[t] = top / 127.0; }
}
