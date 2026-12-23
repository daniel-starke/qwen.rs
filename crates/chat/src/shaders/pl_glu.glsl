#version 450
#include "common.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// The SwiGLU silu(g) u of rows of K values [n][K] f16, transformed by orthonormal Hadamard matrices
// of B, 1024 or 2048, as f16, and the largest magnitude of each block, for `pl_quant.glsl`.
// Grid: x = K / B, y = positions.
layout(local_size_x_id = 2) in;
layout(constant_id = 0) const uint K = 17408;
layout(constant_id = 1) const uint B = 1024;
const uint SGS = B / 128u;
layout(push_constant) uniform Pc { H4 g; H4 u; H4 o; F1 mx; };
shared vec4 ex[B / 4u];

void main() {
    uint l = gl_SubgroupInvocationID, s = gl_SubgroupID;
    uint at = (gl_WorkGroupID.y * K + gl_WorkGroupID.x * B) / 4u + LANE;
    vec4 v = vec4(g.v[at]);
    v = v / (1.0 + exp(-v)) * vec4(u.v[at]);
    v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = vec4(v.xy + v.zw, v.xy - v.zw);
    [[unroll]] for (uint b = 1u; b < 32u; b <<= 1u) {
        vec4 p = subgroupShuffleXor(v, b);
        v = (l & b) == 0u ? v + p : p - v;
    }
    ex[LANE] = v;
    barrier();
    v = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < SGS; j++) {
        vec4 p = ex[j * 32u + l];
        v += (bitCount(j & s) & 1) == 0 ? p : -p;
    }
    if (B == 1024u) { v /= 32.0; } else { v *= inversesqrt(float(B)); }
    o.v[at] = f16vec4(v);
    vec4 a = abs(v);
    float m = subgroupMax(max(max(a.x, a.y), max(a.z, a.w)));
    barrier();
    if (l == 0u) { ex[s].x = m; }
    barrier();
    if (LANE == 0u) {
        [[unroll]] for (uint j = 1u; j < SGS; j++) { m = max(m, ex[j].x); }
        mx.v[gl_WorkGroupID.y * (K / B) + gl_WorkGroupID.x] = m;
    }
}
