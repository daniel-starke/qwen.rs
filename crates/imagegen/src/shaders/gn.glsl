#version 450
#include "../../../chat/src/shaders/common.glsl"
// A group norm's per-channel scale and shift: of `x` [n][c] f32 in groups of c / G channels,
// `a`[ch] = gamma[ch] / sqrt(var + eps) and `b`[ch] = beta[ch] - mean a[ch], the mean and the
// variance over every pixel of the channel's group (two passes).
// Grid: x = groups.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { F1 x; F1 gamma; F1 beta; F1 a; F1 b; uint n; uint c; uint groups; float eps; };
shared float part[8];

float total(float s) {
    s = subgroupAdd(s);
    barrier();
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = s; }
    barrier();
    s = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { s += part[g]; }
    return s;
}

void main() {
    uint g = gl_WorkGroupID.x, cg = c / groups, c0 = g * cg, l = LANE;
    uint m = n * cg;
    float s = 0.0;
    for (uint i = l; i < m; i += 256u) { s += x.v[(i / cg) * c + c0 + i % cg]; }
    float mean = total(s) / float(m);
    float q = 0.0;
    for (uint i = l; i < m; i += 256u) { float v = x.v[(i / cg) * c + c0 + i % cg] - mean; q += v * v; }
    float r = inversesqrt(total(q) / float(m) + eps);
    for (uint i = l; i < cg; i += 256u) {
        float sc = gamma.v[c0 + i] * r;
        a.v[c0 + i] = sc;
        b.v[c0 + i] = beta.v[c0 + i] - mean * sc;
    }
}
