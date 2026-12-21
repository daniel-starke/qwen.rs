#version 450
#include "../../../chat/src/shaders/common.glsl"
// A transformer block's modulated layer norm: `x` [n][4096] f32 to `o` f16,
// o = LN(x) * (1 + s), the norm without weight or bias. With F32 `o` is f32.
// Grid: y = rows.
layout(local_size_x = 256) in;
#ifdef F32
#define O V4
#define OT vec4
#else
#define O H4
#define OT f16vec4
#endif
layout(push_constant) uniform Pc { V4 x; V4 s; O o; float eps; };
shared vec2 part[8];

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * 1024u;
    vec4 v[4];
    float m = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) { v[j] = x.v[at + i + j * 256u]; m += dot(v[j], vec4(1.0)); }
    m = subgroupAdd(m);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID].x = m; }
    barrier();
    m = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { m += part[g].x; }
    m /= 4096.0;
    float q = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) { v[j] -= m; q += dot(v[j], v[j]); }
    q = subgroupAdd(q);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID].y = q; }
    barrier();
    q = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { q += part[g].y; }
    float r = inversesqrt(q / 4096.0 + eps);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint c = i + j * 256u;
        o.v[at + c] = OT(v[j] * r * (1.0 + s.v[c]));
    }
}
