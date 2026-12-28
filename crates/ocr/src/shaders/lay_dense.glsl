#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "fn.glsl"
// `y` [n][R] = f(`w` [R][K] (`x` [n][K] + `p` [n][K]) + `b` [R]), all f32. `p` may be none.
// A workgroup takes B rows, for which it reads the matrix once.
// Grid: x, y = rows / B, 32768 in x.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint K = 256;
layout(constant_id = 1) const uint R = 256;
layout(constant_id = 2) const uint ACT = 0;
layout(push_constant) uniform Pc { V4 x; V4 p; V4 w; F1 b; F1 y; uint n; };
const uint B = 8u;

void main() {
    uint t0 = (gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x) * B;
    if (t0 >= n) { return; }
    // (behind the last row it is computed again)
    uint t[B];
    [[unroll]] for (uint i = 0u; i < B; i++) { t[i] = min(t0 + i, n - 1u); }
    bool more = uvec2(p) != uvec2(0u);
    for (uint r = LANE; r < R; r += 64u) {
        float s[B];
        [[unroll]] for (uint i = 0u; i < B; i++) { s[i] = b.v[r]; }
        for (uint k = 0u; k < K / 4u; k++) {
            vec4 a = w.v[r * (K / 4u) + k], v[B];
            [[unroll]] for (uint i = 0u; i < B; i++) { v[i] = x.v[t[i] * (K / 4u) + k]; }
            if (more) { [[unroll]] for (uint i = 0u; i < B; i++) { v[i] += p.v[t[i] * (K / 4u) + k]; } }
            [[unroll]] for (uint i = 0u; i < B; i++) { s[i] += dot(a, v[i]); }
        }
        [[unroll]] for (uint i = 0u; i < B; i++) { y.v[t[i] * R + r] = fn(vec4(s[i]), ACT).x; }
    }
}
