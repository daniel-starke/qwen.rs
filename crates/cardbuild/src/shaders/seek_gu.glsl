#version 450
#include "common.glsl"
// Local search over gate's and up's codes (`search.rs`), one row a workgroup: columns in the order
// `ord` [steps], each code moved one step down the gradient if that lowers the row's error
//   e P e^T + sum_t v_t (e x_t)^2,  e = w - s q.
// `z` [n][k] = e P and `y` [n][ld] = v (e x) are kept up to date, `d` [n][k] is the
// curvature; `x` [k][ld] has the samples in its columns.
// Grid: n.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 2048;
// vec4 of samples that fit here; with 1 they stay in `y`
layout(constant_id = 1) const uint T4 = 1024;
layout(push_constant) uniform Pc {
    F1 q; F1 s; V4 z; V4 y; V4 x; V4 v; V4 p; F1 d; U1 ord;
    uint n; uint steps; uint ld; float lo; float hi;
};
layout(buffer_reference, std430, buffer_reference_align = 16) coherent buffer C4 { vec4 v[]; };

shared vec4 sy[T4];
shared vec4 sz[K / 4u];
shared float16_t sq[K];
// the subgroups' sums of this step and the last
shared float part[2][4];

void main() {
    uint row = GROUP, l = LANE, t4 = ld / 4u, k4 = K / 4u;
    if (row >= n) { return; }
    bool far = T4 == 1u;
    C4 yb = C4(uvec2(y));
    float sc = s.v[row];
    for (uint i = l; i < K; i += 128u) { sq[i] = float16_t(q.v[row * K + i]); }
    for (uint i = l; i < k4; i += 128u) { sz[i] = z.v[row * k4 + i]; }
    if (!far) { for (uint i = l; i < t4; i += 128u) { sy[i] = y.v[row * t4 + i]; } }
    barrier();
    for (uint step = 0u; step < steps; step++) {
        uint i = ord.v[step];
        float g = (i >> 2u) % 128u == l ? sz[i >> 2u][i & 3u] : 0.0;
        for (uint j = l; j < t4; j += 128u) {
            g += dot(far ? yb.v[row * t4 + j] : sy[j], x.v[i * t4 + j]);
        }
        uint now = step & 1u;
        part[now][gl_SubgroupID] = subgroupAdd(g);
        barrier();
        g = part[now][0] + part[now][1] + part[now][2] + part[now][3];
        float was = float(sq[i]), by = g > 0.0 ? 1.0 : -1.0, to = was + by;
        if (to < lo || to > hi) { continue; }
        float h = by * sc;
        if (h * h * d.v[row * K + i] - 2.0 * h * g >= 0.0) { continue; }
        // (the others read the code at this column's next turn only)
        barrier();
        if (l == 0u) { sq[i] = float16_t(to); }
        for (uint j = l; j < k4; j += 128u) { sz[j] -= h * p.v[i * k4 + j]; }
        for (uint j = l; j < t4; j += 128u) {
            vec4 c = h * x.v[i * t4 + j] * v.v[row * t4 + j];
            if (far) { yb.v[row * t4 + j] -= c; } else { sy[j] -= c; }
        }
    }
    barrier();
    for (uint i = l; i < K; i += 128u) { q.v[row * K + i] = float(sq[i]); }
}
