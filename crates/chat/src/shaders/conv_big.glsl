#version 450
#include "common.glsl"
#include "dims.glsl"
// The delta-net's convolution of `conv.glsl` for a piece, `o` f16 (for `recur_big.glsl`): a lane takes RUN positions,
// so that it loads a row once and not for each of the four that read it. A subgroup is a head.
// Grid: x = heads / 8, y = positions / RUN.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint RUN = 16;
layout(push_constant) uniform Pc { V4 x; V4 h; V4 w; H4 o; uint n; };

void main() {
    uint t0 = gl_WorkGroupID.y * RUN, hd = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    uint i = hd * 32u + gl_SubgroupInvocationID;
    mat4 k = transpose(mat4(w.v[4u * i], w.v[4u * i + 1u], w.v[4u * i + 2u], w.v[4u * i + 3u]));
    vec4 v[RUN + 3u];
    [[unroll]] for (uint j = 0u; j < RUN + 3u; j++) {
        // (the rows before the call's are in `h`)
        uint p = t0 + j;
        v[j] = p < 3u ? h.v[p * QKV4 + i] : p - 3u < n ? x.v[(p - 3u) * QKV4 + i] : vec4(0.0);
    }
    [[unroll]] for (uint r = 0u; r < RUN; r++) {
        vec4 a = vec4(0.0);
        [[unroll]] for (uint j = 0u; j < 4u; j++) { a += k[j] * v[r + j]; }
        a /= 1.0 + exp(-a);
        if (hd < 32u) {
            a *= inversesqrt(subgroupAdd(dot(a, a)) + EPS);
            if (hd < 16u) { a *= inversesqrt(128.0); }
        }
        if (t0 + r < n) { o.v[(t0 + r) * QKV4 + i] = f16vec4(a); }
    }
}
