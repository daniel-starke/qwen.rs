#version 450
#include "../../../chat/src/shaders/common.glsl"
#define ACT 2u
#include "../../../chat/src/shaders/gelu.glsl"
// The projector's layer norm by the weight and then the bias in `w` [2][1536], and GELU: `x` [n][1536] f32
// to `y` f16.
// Grid: y = rows.
layout(local_size_x = 384) in;
layout(push_constant) uniform Pc { V4 x; V4 w; H4 y; };
shared float part[12];

float all(float a) {
    a = subgroupAdd(a);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = a; }
    barrier();
    a = 0.0;
    [[unroll]] for (uint g = 0u; g < 12u; g++) { a += part[g]; }
    barrier();
    return a / 1536.0;
}

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * 384u + i;
    vec4 v = x.v[at];
    v -= all(dot(v, vec4(1.0)));
    v = v * inversesqrt(all(dot(v, v)) + 1e-5) * w.v[i] + w.v[384u + i];
    y.v[at] = f16vec4(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));
}
