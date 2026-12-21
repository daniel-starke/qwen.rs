#version 450
#include "../../../chat/src/shaders/common.glsl"
// The steps of MiniMax-H3-Image's VAE decoder around its products, `y` [n][R] f32, by MODE:
//   0  y[t][r] += b[r]
//   1  x[t][r] += s[r] (y[t][r] + b[r]), `x` [n][R] f32 (a residual scaled per channel)
//   2  h[t][r] = (y[t][r] + b[r]) silu(y[t][R + r] + b[R + r]), `y` [n][2 R], `h` [n][R] f16
//   3  h[t][r] = LayerNorm(x[t]) s[r] + b[r], `x` [n][R] f32 to `h` f16
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint MODE = 0;
layout(constant_id = 1) const uint R = 1024;
layout(push_constant) uniform Pc { F1 y; F1 b; F1 x; F1 s; H1 h; float eps; };
shared float part[8];

float total(float v) {
    v = subgroupAdd(v);
    barrier();
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = v; }
    barrier();
    v = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { v += part[g]; }
    return v;
}

void main() {
    uint t = gl_WorkGroupID.y, l = LANE;
    if (MODE == 0u) {
        for (uint r = l; r < R; r += 256u) { y.v[t * R + r] += b.v[r]; }
    } else if (MODE == 1u) {
        for (uint r = l; r < R; r += 256u) { x.v[t * R + r] += s.v[r] * (y.v[t * R + r] + b.v[r]); }
    } else if (MODE == 2u) {
        for (uint r = l; r < R; r += 256u) {
            float v = y.v[t * 2u * R + r] + b.v[r], g = y.v[t * 2u * R + R + r] + b.v[R + r];
            h.v[t * R + r] = float16_t(v * (g / (1.0 + exp(-g))));
        }
    } else {
        float m = 0.0;
        for (uint r = l; r < R; r += 256u) { m += x.v[t * R + r]; }
        m = total(m) / float(R);
        float q = 0.0;
        for (uint r = l; r < R; r += 256u) { float v = x.v[t * R + r] - m; q += v * v; }
        float inv = inversesqrt(total(q) / float(R) + eps);
        for (uint r = l; r < R; r += 256u) { h.v[t * R + r] = float16_t((x.v[t * R + r] - m) * inv * s.v[r] + b.v[r]); }
    }
}
