#version 450
#include "../../../chat/src/shaders/common.glsl"
// The logarithms of the probabilities of some labels: of each row of the logits `x` [n][N] f32 those of the `m`
// labels `which`, to `y` [n][m] f32.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint N = 14976;
layout(push_constant) uniform Pc { V4 x; U1 which; F1 y; uint m; };
shared float part[8];

void main() {
    uint t = gl_WorkGroupID.y, at = t * (N / 4u), l = LANE;
    float top = -1e30;
    for (uint i = l; i < N / 4u; i += 256u) {
        vec4 v = x.v[at + i];
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    top = subgroupMax(top);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = top; }
    barrier();
    [[unroll]] for (uint g = 0u; g < 8u; g++) { top = max(top, part[g]); }
    barrier();
    float sum = 0.0;
    for (uint i = l; i < N / 4u; i += 256u) { sum += dot(exp(x.v[at + i] - top), vec4(1.0)); }
    sum = subgroupAdd(sum);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = sum; }
    barrier();
    sum = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { sum += part[g]; }
    top += log(sum);
    for (uint i = l; i < m; i += 256u) {
        uint c = which.v[i];
        y.v[t * m + i] = x.v[at + c / 4u][c % 4u] - top;
    }
}
