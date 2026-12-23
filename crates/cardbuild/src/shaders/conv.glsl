#version 450
#include "common.glsl"
// The gated delta-net's causal convolution over 4 positions of the `nq` channels of `x` [n][nq]
// with `w` [nq][4], SiLU, and the norms of the 16 query heads (over sqrt(128)
// too) and the 16 key heads of 128 channels that come first.
// With QUERIES the 16 query heads alone, without their norm, to `y` [n][2048].
// Grid: the heads of all positions.
layout(local_size_x = 128) in;
layout(constant_id = 0) const bool QUERIES = false;
layout(push_constant) uniform Pc { F1 x; F1 w; F1 y; uint n; uint nq; };

shared float part[4];

void main() {
    uint g = GROUP, l = LANE, heads = QUERIES ? 16u : nq / 128u;
    if (g >= n * heads) { return; }
    uint t = g / heads, h = g % heads, c = h * 128u + l;
    float v = 0.0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        if (t + j >= 3u) { v += w.v[c * 4u + j] * x.v[(t + j - 3u) * nq + c]; }
    }
    v = silu(v);
    if (h < 32u && !QUERIES) {
        part[gl_SubgroupID] = subgroupAdd(v * v);
        barrier();
        v *= 1.0 / sqrt(part[0] + part[1] + part[2] + part[3] + EPS);
        if (h < 16u) { v *= 1.0 / sqrt(128.0); }
    }
    y.v[t * heads * 128u + c] = v;
}
