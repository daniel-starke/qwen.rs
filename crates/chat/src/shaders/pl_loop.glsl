#version 450
#include "common.glsl"
#include "dims.glsl"
// The residual's rows `x` [n][W] before a visit of layers that run more than once:
//   x = r - (r . a) / (a . a + eps) a + a  with  r = decay x
// `a`, what was written before the first visit, is in `o` [n][W]; the first visit makes it, scale times
// the projection's result `y`, and starts from the rows `first` [..][W] of the positions from `pos` on
// in place of x. A lane has two vec4 of a row.
// Grid: y = positions.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const bool FIRST = false;
const uint SG = W4 / 64u;
layout(push_constant) uniform Pc { V4 x; V4 o; V4 decay; V4 y; V4 scale; H4 first; U1 pos; float eps; };
shared vec2 ss[SG];

void main() {
    uint t = gl_WorkGroupID.y, at = t * W4;
    vec4 a[2], r[2];
    [[unroll]] for (uint u = 0u; u < 2u; u++) {
        uint e = u * (W4 / 2u) + LANE;
        if (FIRST) {
            a[u] = y.v[at + e] * scale.v[e];
            o.v[at + e] = a[u];
            r[u] = vec4(first.v[(pos.v[0] + t) * W4 + e]) * decay.v[e];
        } else {
            a[u] = o.v[at + e];
            r[u] = x.v[at + e] * decay.v[e];
        }
    }
    vec2 s = vec2(dot(r[0], a[0]) + dot(r[1], a[1]), dot(a[0], a[0]) + dot(a[1], a[1]));
    ss[gl_SubgroupID] = subgroupAdd(s);
    barrier();
    s = vec2(0.0);
    [[unroll]] for (uint j = 0u; j < SG; j++) { s += ss[j]; }
    float c = 1.0 - s.x / (s.y + eps);
    [[unroll]] for (uint u = 0u; u < 2u; u++) { x.v[at + u * (W4 / 2u) + LANE] = r[u] + c * a[u]; }
}
