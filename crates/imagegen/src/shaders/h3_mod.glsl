#version 450
#include "../../../chat/src/shaders/common.glsl"
// MiniMax-H3-Image's modulated RMSNorm: `x` [n][D] f32 to `o`, o = RMSNorm(x) w (1 + scale) +
// shift, with `m` [2][D] (shift, scale). f16, or with F32 f32.
// Grid: y = rows.
#ifdef F32
#define O V4
#define OT vec4
#else
#define O H4
#define OT f16vec4
#endif
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint D = 5376;
layout(push_constant) uniform Pc { V4 x; V4 w; V4 m; O o; float eps; };
shared float part[8];
const uint N = (D / 4u + 255u) / 256u;

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * (D / 4u);
    vec4 v[N];
    float q = 0.0;
    [[unroll]] for (uint j = 0u; j < N; j++) {
        uint c = i + j * 256u;
        v[j] = c < D / 4u ? x.v[at + c] : vec4(0.0);
        q += dot(v[j], v[j]);
    }
    q = subgroupAdd(q);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = q; }
    barrier();
    q = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { q += part[g]; }
    float r = inversesqrt(q / float(D) + eps);
    [[unroll]] for (uint j = 0u; j < N; j++) {
        uint c = i + j * 256u;
        if (c < D / 4u) { o.v[at + c] = OT(v[j] * r * w.v[c] * (1.0 + m.v[D / 4u + c]) + m.v[c]); }
    }
}
