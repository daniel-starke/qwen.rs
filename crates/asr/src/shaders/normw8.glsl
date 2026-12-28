#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
#include "tile8.glsl"
// The decoder's RMS norms: with ADD the result `y` f32 of a layer's part goes to the residual `r` f32, rows of 1024, and
// that through the next part's norm by `w` to int8 rows `h` in tiles, whose blocks of 128 have scales `hs`.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const bool ADD = true;
layout(push_constant) uniform Pc { V4 y; V4 r; V4 w; U1 h; F1 hs; };
shared float part[8];

void main() {
    uint i = LANE, t = gl_WorkGroupID.y, at = t * 256u + i;
    vec4 a = r.v[at];
    if (ADD) {
        a += y.v[at];
        r.v[at] = a;
    }
    float q = subgroupAdd(dot(a, a));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = q; }
    a *= w.v[i];
    float top = largest(a);
    h.v[TILED8(t, i, 256u)] = four(a * (127.0 / top));
    barrier();
    q = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { q += part[g]; }
    if (gl_SubgroupInvocationID == 0u) { hs.v[gl_SubgroupID * CALL + t] = top * inversesqrt(q / 1024.0 + EPS) / 127.0; }
}
