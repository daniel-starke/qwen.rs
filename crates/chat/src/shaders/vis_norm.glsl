#version 450
#include "common.glsl"
// The vision tower's layer norm: `x` [n][W] f32 to `o` f16, with the weight
// and then the bias in `w` [2][W].
// With WIDE the rows are 4 W wide, a merged token's four patches. With PLUS the rows are the sums of
// `x` and `p`, and `o` is f32.
// Grid: y = rows.
#ifndef W
#define W 1152
#endif
#define LANES (W / 4)
#define PARTS (W / 128)
layout(local_size_x = LANES) in;
#ifdef PLUS
layout(push_constant) uniform Pc { V4 x; V4 w; V4 o; V4 p; };
#else
layout(push_constant) uniform Pc { V4 x; V4 w; H4 o; };
#endif
shared vec2 part[PARTS];

#ifdef WIDE
void main() {
    uint i = LANE, at = gl_WorkGroupID.y * 1152u;
    vec4 v[4];
    float m = 0.0, s = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) { v[j] = x.v[at + i + j * 288u]; m += dot(v[j], vec4(1.0)); }
    part[gl_SubgroupID].x = subgroupAdd(m);
    barrier();
    m = 0.0;
    [[unroll]] for (uint g = 0u; g < 9u; g++) { m += part[g].x; }
    [[unroll]] for (uint j = 0u; j < 4u; j++) { v[j] -= m / 4608.0; s += dot(v[j], v[j]); }
    barrier();
    part[gl_SubgroupID].y = subgroupAdd(s);
    barrier();
    s = 0.0;
    [[unroll]] for (uint g = 0u; g < 9u; g++) { s += part[g].y; }
    s = inversesqrt(s / 4608.0 + EPS);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint c = i + j * 288u;
        o.v[at + c] = f16vec4(v[j] * s * w.v[c] + w.v[1152u + c]);
    }
}
#else
void main() {
    uint i = LANE, at = gl_WorkGroupID.y * uint(LANES) + i;
    vec4 v = x.v[at];
#ifdef PLUS
    v += p.v[at];
#endif
    part[gl_SubgroupID].x = subgroupAdd(dot(v, vec4(1.0)));
    barrier();
    float m = 0.0;
    [[unroll]] for (uint g = 0u; g < uint(PARTS); g++) { m += part[g].x; }
    v -= m / float(W);
    barrier();
    part[gl_SubgroupID].y = subgroupAdd(dot(v, v));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint g = 0u; g < uint(PARTS); g++) { s += part[g].y; }
    v = v * inversesqrt(s / float(W) + EPS) * w.v[i] + w.v[uint(LANES) + i];
#ifdef PLUS
    o.v[at] = v;
#else
    o.v[at] = f16vec4(v);
#endif
}
#endif
