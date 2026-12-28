#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/dims.glsl"
// The delta-net's convolution of `chat`'s `conv.glsl` over a whole sequence `x` [n][32 + HV][128] f16, with
// nothing before its first row: each row with the three before it, or with BACK the three behind it,
// kernel `w` [..][4], then silu; query and key heads are l2-normalized, the queries also divided
// by sqrt(128), to `o` f16. `u` [n][16][128] f16: the queries without that, unless it is null.
// A subgroup is a head, and a lane takes RUN positions, so that it loads a row once and not for each of the four that
// read it. Grid: x = heads / 8, y = positions / RUN.
layout(local_size_x = 256) in;
layout(constant_id = 0) const bool BACK = false;
layout(constant_id = 1) const uint RUN = 16;
layout(push_constant) uniform Pc { H4 x; V4 w; H4 o; H4 u; uint n; };

void main() {
    uint t0 = gl_WorkGroupID.y * RUN, hd = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    uint i = hd * 32u + gl_SubgroupInvocationID;
    mat4 k = transpose(mat4(w.v[4u * i], w.v[4u * i + 1u], w.v[4u * i + 2u], w.v[4u * i + 3u]));
    vec4 v[RUN + 3u];
    [[unroll]] for (uint j = 0u; j < RUN + 3u; j++) {
        // (from three rows before the run's on, or to three behind them)
        uint p = BACK ? t0 + j : t0 + j - 3u;
        v[j] = p < n ? vec4(x.v[p * QKV4 + i]) : vec4(0.0);
    }
    [[unroll]] for (uint r = 0u; r < RUN; r++) {
        uint t = t0 + r;
        vec4 a = vec4(0.0);
        [[unroll]] for (uint d = 0u; d < 4u; d++) { a += k[3u - d] * v[BACK ? r + d : r + 3u - d]; }
        a /= 1.0 + exp(-a);
        if (hd < 16u && t < n && uvec2(u) != uvec2(0u)) { u.v[t * 512u + i] = f16vec4(a); }
        if (hd < 32u) {
            a *= inversesqrt(subgroupAdd(dot(a, a)) + EPS);
            if (hd < 16u) { a *= inversesqrt(128.0); }
        }
        if (t < n) { o.v[t * QKV4 + i] = f16vec4(a); }
    }
}
