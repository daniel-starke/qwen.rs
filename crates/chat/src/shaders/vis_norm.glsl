#version 450
#include "common.glsl"
// The vision tower's layer norm: `x` [n][1152] f32 to `o` f16, with the weight
// and then the bias in `w` [2][1152].
// With WIDE the rows are 4608 wide, a merged token's four patches.
// Grid: y = rows.
layout(local_size_x = 288) in;
layout(push_constant) uniform Pc { V4 x; V4 w; H4 o; };
shared vec2 part[9];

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
    uint i = LANE, at = gl_WorkGroupID.y * 288u + i;
    vec4 v = x.v[at];
    part[gl_SubgroupID].x = subgroupAdd(dot(v, vec4(1.0)));
    barrier();
    float m = 0.0;
    [[unroll]] for (uint g = 0u; g < 9u; g++) { m += part[g].x; }
    v -= m / 1152.0;
    barrier();
    part[gl_SubgroupID].y = subgroupAdd(dot(v, v));
    barrier();
    float s = 0.0;
    [[unroll]] for (uint g = 0u; g < 9u; g++) { s += part[g].y; }
    o.v[at] = f16vec4(v * inversesqrt(s / 1152.0 + EPS) * w.v[i] + w.v[288u + i]);
}
#endif
