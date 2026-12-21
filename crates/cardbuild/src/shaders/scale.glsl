#version 450
#include "common.glsl"
// A scale for each of `n` rows of `k` weights with codes from -hi - 1 to hi: of 21 from half of
// max |w| / hi up to all of it, the one with the least squared error to the nearest codes. With
// `hi` 0: `f` times the root mean square of the row.
// Grid: n.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 w; F1 o; uint n; uint k; uint hi; float f1; };

shared float part[4][21];

void main() {
    uint row = GROUP, l = LANE;
    if (row >= n) { return; }
    if (hi == 0u) {
        float q = 0.0;
        for (uint i = l; i < k; i += 128u) { float v = w.v[row * k + i]; q += v * v; }
        part[gl_SubgroupID][0] = subgroupAdd(q);
        barrier();
        if (l == 0u) { o.v[row] = sqrt((part[0][0] + part[1][0] + part[2][0] + part[3][0]) / float(k)) * f1; }
        return;
    }
    float m = 0.0;
    for (uint i = l; i < k; i += 128u) { m = max(m, abs(w.v[row * k + i])); }
    part[gl_SubgroupID][0] = subgroupMax(m);
    barrier();
    m = max(max(max(part[0][0], part[1][0]), max(part[2][0], part[3][0])), 1e-12);
    barrier();
    float e[21], f = float(hi);
    [[unroll]] for (uint g = 0u; g < 21u; g++) { e[g] = 0.0; }
    for (uint i = l; i < k; i += 128u) {
        float v = w.v[row * k + i];
        [[unroll]] for (uint g = 0u; g < 21u; g++) {
            float s = m * (0.5 + 0.025 * float(g)) / f;
            float d = clamp(roundEven(v / s), -f - 1.0, f) * s - v;
            e[g] += d * d;
        }
    }
    [[unroll]] for (uint g = 0u; g < 21u; g++) { part[gl_SubgroupID][g] = subgroupAdd(e[g]); }
    barrier();
    if (l == 0u) {
        float best = 1e38, s = m / f;
        for (uint g = 0u; g < 21u; g++) {
            float v = part[0][g] + part[1][g] + part[2][g] + part[3][g];
            if (v < best) { best = v; s = m * (0.5 + 0.025 * float(g)) / f; }
        }
        o.v[row] = s;
    }
}
