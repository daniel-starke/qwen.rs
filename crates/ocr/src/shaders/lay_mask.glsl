#version 450
#include "../../../chat/src/shaders/common.glsl"
// The boxes that the queries start from: that of the pixels of `x` [200 200][64] f16, of which 32 channels
// count, whose product with the query's row of `q` [n][32] f32 is more than 0. `y` [n]: middle, width and
// height by the page's, no closer to 0 or 1 than 1e-5.
// A workgroup takes B of the `n` queries, for which it reads the pixels once.
// Grid: y = queries / B.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 q; H4 x; V4 y; uint n; };
const uint SIDE = 200u, B = 4u;
shared vec4 part[8u * B];

void main() {
    uint t[B];
    [[unroll]] for (uint j = 0u; j < B; j++) { t[j] = min(gl_WorkGroupID.y * B + j, n - 1u); }
    // the least column and row, and the largest ones, negative
    vec4 b[B];
    [[unroll]] for (uint j = 0u; j < B; j++) { b[j] = vec4(1e9); }
    vec4 a[B * 8u];
    [[unroll]] for (uint j = 0u; j < B; j++) { [[unroll]] for (uint d = 0u; d < 8u; d++) { a[j * 8u + d] = q.v[t[j] * 8u + d]; } }
    for (uint i = LANE; i < SIDE * SIDE; i += 256u) {
        vec4 v[8];
        [[unroll]] for (uint d = 0u; d < 8u; d++) { v[d] = vec4(x.v[i * 16u + d]); }
        vec2 p = vec2(i % SIDE, i / SIDE);
        [[unroll]] for (uint j = 0u; j < B; j++) {
            float s = 0.0;
            [[unroll]] for (uint d = 0u; d < 8u; d++) { s += dot(a[j * 8u + d], v[d]); }
            if (s > 0.0) { b[j] = min(b[j], vec4(p, -p)); }
        }
    }
    [[unroll]] for (uint j = 0u; j < B; j++) {
        b[j] = subgroupMin(b[j]);
        if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID * B + j] = b[j]; }
    }
    barrier();
    uint j = LANE;
    if (j >= B) { return; }
    vec4 c = vec4(1e9);
    [[unroll]] for (uint g = 0u; g < 8u; g++) { c = min(c, part[g * B + j]); }
    vec4 box = vec4(0.0);
    if (c.x < 1e9) {
        vec2 lo = c.xy / float(SIDE), hi = (1.0 - c.zw) / float(SIDE);
        box = vec4((lo + hi) * 0.5, hi - lo);
    }
    vec4 u = max(box, 1e-5), l = max(1.0 - box, 1e-5);
    y.v[t[j]] = u / (u + l);
}
