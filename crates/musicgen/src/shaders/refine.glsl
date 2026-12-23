#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/dims.glsl"
// What a row's queries read of 16 learned keys and values of each head, added to the residual:
//   x[t] += sum_r softmax_r(f q[t] . k[r]) v[r]   for the rows t from `from` on
// `q` [..][W / D][D] f16, `k` and `v` [W / D][16][D], `x` [..][W]. A subgroup has 128 values.
// Grid: y = rows.
layout(local_size_x_id = 1) in;
layout(constant_id = 0) const uint D = 128;
const uint SG = W / 128u, PH = D / 128u;
layout(push_constant) uniform Pc { H4 q; V4 k; V4 v; V4 x; uint from; float f; };
shared float part[SG * 16u];

void main() {
    uint t = from + gl_WorkGroupID.y, l = gl_SubgroupInvocationID, g = gl_SubgroupID;
    // this subgroup's quarter vectors of its head's row
    uint h = g / PH, i = g % PH * 32u + l;
    vec4 a = vec4(q.v[t * W4 + LANE]);
    [[unroll]] for (uint r = 0u; r < 16u; r++) {
        float s = subgroupAdd(dot(a, k.v[(h * 16u + r) * (D / 4u) + i]));
        if (l == 0u) { part[g * 16u + r] = s; }
    }
    barrier();
    float s[16], top = -1e30;
    [[unroll]] for (uint r = 0u; r < 16u; r++) {
        s[r] = 0.0;
        [[unroll]] for (uint j = 0u; j < PH; j++) { s[r] += part[(h * PH + j) * 16u + r]; }
        s[r] *= f;
        top = max(top, s[r]);
    }
    float all = 0.0;
    vec4 o = vec4(0.0);
    [[unroll]] for (uint r = 0u; r < 16u; r++) {
        float p = exp(s[r] - top);
        all += p;
        o += p * v.v[(h * 16u + r) * (D / 4u) + i];
    }
    x.v[t * W4 + LANE] += o / all;
}
