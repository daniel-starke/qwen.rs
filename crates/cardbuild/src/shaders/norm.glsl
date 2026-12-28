#version 450
#include "common.glsl"
// RMS norm of `n` rows of K values: y = x / rms(x) * w, where the weights repeat every `wr`
// rows. With `cs`, the cosines and sines of each position, the rows are those of `heads`
// heads, `ld` values apart, the first RD values are then rotated, the first half of them with the
// second, and the result has the heads outermost.
// Grid: the rows.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 2048;
layout(constant_id = 1) const uint RD = 64;
layout(constant_id = 2) const float E = EPS;
layout(push_constant) uniform Pc { F1 x; F1 w; F1 y; F1 cs; uint n; uint wr; uint ld; uint heads; };

shared float part[4];
shared float r[RD];

void main() {
    uint row = GROUP, l = LANE;
    if (row >= n) { return; }
    float s = 0.0;
    for (uint i = l; i < K; i += 128u) { float v = x.v[row * ld + i]; s += v * v; }
    part[gl_SubgroupID] = subgroupAdd(s);
    barrier();
    float f = 1.0 / sqrt((part[0] + part[1] + part[2] + part[3]) / float(K) + E);
    if (uvec2(cs) == uvec2(0u)) {
        uint wo = row % wr * K;
        for (uint i = l; i < K; i += 128u) { y.v[row * K + i] = x.v[row * ld + i] * f * w.v[wo + i]; }
        return;
    }
    uint t = row / heads, o = (row % heads * (n / heads) + t) * K;
    if (l < RD) { r[l] = x.v[row * ld + l] * f * w.v[l]; }
    barrier();
    for (uint i = l; i < K; i += 128u) {
        float v;
        if (i < RD) {
            uint h = RD / 2u, p = i & (h - 1u);
            float c = cs.v[(t * h + p) * 2u], z = cs.v[(t * h + p) * 2u + 1u];
            v = i < h ? r[p] * c - r[p + h] * z : r[p + h] * c + r[p] * z;
        } else {
            v = x.v[row * ld + i] * f * w.v[i];
        }
        y.v[o + i] = v;
    }
}
