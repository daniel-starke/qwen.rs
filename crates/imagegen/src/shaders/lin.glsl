#version 450
#include "../../../chat/src/shaders/common.glsl"
// A small matrix in f32 (f16 weights `w` [rows][k], k a multiple of 4):
// y[t][r] = f(sum_k w[r][k] x[t][k] (+ b[r])), by ACT:
//   0  as it is
//   1  SiLU
//   2  GELU (tanh form)
//   3  tanh of every second 4096 rows (a modulation's gates)
// With BIAS the bias `b` [rows] is added before.
// Grid: x = rows / 256, y = positions.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint ACT = 0;
layout(constant_id = 1) const uint BIAS = 0;
layout(push_constant) uniform Pc { H4 w; V4 x; F1 y; uint rows; uint k; F1 b; };

void main() {
    uint r = gl_WorkGroupID.x * 256u + LANE, t = gl_WorkGroupID.y, n = k / 4u;
    if (r >= rows) { return; }
    float s = 0.0;
    for (uint i = 0u; i < n; i++) { s += dot(vec4(w.v[r * n + i]), x.v[t * n + i]); }
    if (BIAS != 0u) { s += b.v[r]; }
    if (ACT == 1u) { s = s / (1.0 + exp(-s)); }
    if (ACT == 2u) { s = 0.5 * s * (1.0 + tanh(clamp(0.7978845608 * (s + 0.044715 * s * s * s), -20.0, 20.0))); }
    if (ACT == 3u && ((r >> 12u) & 1u) == 1u) { s = tanh(clamp(s, -20.0, 20.0)); }
    y.v[t * rows + r] = s;
}
