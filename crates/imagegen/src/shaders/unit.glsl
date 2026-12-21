#version 450
#include "../../../chat/src/shaders/common.glsl"
// The build's weight of a position: the f16 rows `x` [n][K] over the root mean square of the
// residual's rows `r` [n][D] they are added to, in place. What a matrix adds to a
// position counts as much as it changes the next norm's result.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint D = 4096;
layout(push_constant) uniform Pc { H4 x; V4 r; };
shared float part[8];

void main() {
    uint t = gl_WorkGroupID.y, l = LANE;
    float s = 0.0;
    for (uint i = l; i < D / 4u; i += 256u) { vec4 v = r.v[t * (D / 4u) + i]; s += dot(v, v); }
    s = subgroupAdd(s);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = s; }
    barrier();
    s = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { s += part[g]; }
    s = inversesqrt(s / float(D) + EPS);
    for (uint i = l; i < K / 4u; i += 256u) { x.v[t * (K / 4u) + i] = f16vec4(vec4(x.v[t * (K / 4u) + i]) * s); }
}
