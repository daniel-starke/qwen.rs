#version 450
#include "../../../chat/src/shaders/common.glsl"
// The encoder's convolution over time: 9 rows of `x` [n][1280] f16 around each one, channel by channel, by `w`
// [9][1280] and the bias behind it, then silu, to int8 rows `y` and their scales `ts` [n]. Rows of another piece are
// not seen: `rows` [n] has the first one of the row's own and their number.
// A workgroup takes ROWS rows, whose neighbors it loads once. Rows up to the next multiple of these are written.
// Grid: y = rows / ROWS.
#define NL 320u
layout(local_size_x = 320) in;
layout(push_constant) uniform Pc { H4 x; V4 w; V2U rows; U1 y; F1 ts; uint n; };
const uint ROWS = 16u, NEAR = ROWS + 8u;
shared vec4 part[ROWS / 4u][NL / 32u];

void main() {
    uint t0 = gl_WorkGroupID.y * ROWS, i = LANE;
    // the rows t0 - 4 on; what is outside of all is outside of every row's own ones too
    f16vec4 a[NEAR];
    [[unroll]] for (uint k = 0u; k < NEAR; k++) { a[k] = x.v[min(max(t0 + k, 4u) - 4u, n - 1u) * NL + i]; }
    vec4 w9[9], s[ROWS], bias = w.v[9u * NL + i];
    [[unroll]] for (uint k = 0u; k < 9u; k++) { w9[k] = w.v[k * NL + i]; }
    vec4 top[ROWS / 4u];
    [[unroll]] for (uint r = 0u; r < ROWS; r++) {
        uvec2 own = rows.v[t0 + r];
        vec4 v = bias;
        // (a row before the first one is one far behind the last)
        [[unroll]] for (uint k = 0u; k < 9u; k++) { v += t0 + r + k - 4u - own.x < own.y ? w9[k] * vec4(a[r + k]) : vec4(0.0); }
        v /= 1.0 + exp(-v);
        s[r] = v;
        v = abs(v);
        top[r / 4u][r % 4u] = max(max(v.x, v.y), max(v.z, v.w));
    }
    [[unroll]] for (uint q = 0u; q < ROWS / 4u; q++) {
        vec4 m = subgroupMax(top[q]);
        if (gl_SubgroupInvocationID == 0u) { part[q][gl_SubgroupID] = m; }
    }
    barrier();
    [[unroll]] for (uint q = 0u; q < ROWS / 4u; q++) {
        vec4 m = vec4(1e-30);
        [[unroll]] for (uint g = 0u; g < NL / 32u; g++) { m = max(m, part[q][g]); }
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            const uint r = q * 4u + e;
            y.v[(t0 + r) * NL + i] = pack32(i8vec4(round(s[r] * (127.0 / m[e]))));
            if (i == r) { ts.v[t0 + r] = m[e] / 127.0; }
        }
    }
}
