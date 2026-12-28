#version 450
#include "../../../chat/src/shaders/common.glsl"
// Attention of `n` rows to each other, 8 heads of 32: queries, keys and values [n][256] f32 to `o`.
// Grid: x = heads, y = rows.
layout(local_size_x = 32) in;
layout(push_constant) uniform Pc { V4 q; V4 k; V4 v; V4 o; uint n; };

float score(vec4 a[8], uint j) {
    float s = 0.0;
    [[unroll]] for (uint d = 0u; d < 8u; d++) { s += dot(a[d], k.v[(j * 8u + gl_WorkGroupID.x) * 8u + d]); }
    return s * 0.1767766953;
}

void main() {
    uint l = gl_SubgroupInvocationID, at = (gl_WorkGroupID.y * 8u + gl_WorkGroupID.x) * 8u;
    vec4 a[8], acc[8];
    [[unroll]] for (uint d = 0u; d < 8u; d++) { a[d] = q.v[at + d]; acc[d] = vec4(0.0); }
    float top = -1e30, sum = 0.0;
    for (uint j = l; j < n; j += 32u) { top = max(top, score(a, j)); }
    top = subgroupMax(top);
    for (uint j = l; j < n; j += 32u) {
        float w = exp(score(a, j) - top);
        sum += w;
        [[unroll]] for (uint d = 0u; d < 8u; d++) { acc[d] += w * v.v[(j * 8u + gl_WorkGroupID.x) * 8u + d]; }
    }
    sum = subgroupAdd(sum);
    [[unroll]] for (uint d = 0u; d < 8u; d++) {
        vec4 r = subgroupAdd(acc[d]) / sum;
        if (l == d) { o.v[at + d] = r; }
    }
}
