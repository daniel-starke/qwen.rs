#version 450
#include "../../../chat/src/shaders/common.glsl"
// The mean of each row of `x` [n][256] f32 and that of the squares of what its values are off it, to `y` [n].
// Grid: y = rows.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; V2 y; };
shared float part[2];

float mean(float v) {
    v = subgroupAdd(v);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = v; }
    barrier();
    v = (part[0] + part[1]) / 256.0;
    barrier();
    return v;
}

void main() {
    uint t = gl_WorkGroupID.y;
    vec4 a = x.v[t * 64u + LANE];
    float m = mean(dot(a, vec4(1.0)));
    a -= m;
    float q = mean(dot(a, a));
    if (LANE == 0u) { y.v[t] = vec2(m, q); }
}
