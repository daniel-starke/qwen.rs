#version 450
#include "common.glsl"
// A scale `s` for each row of k weights `w`: `cardbuild::qwen4::trellis::scales_by`, the best of TRIES, each a
// tenth larger than the one before, by the code's error of ERROR levels and what is cut off at the last level.
// Grid: the rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint TRIES = 24;
layout(constant_id = 1) const float ERROR = 3.1;
layout(push_constant) uniform Pc { F1 w; F1 s; uint n; uint k; };

#define LAST 123.0

shared float part[8][TRIES];

void main() {
    uint row = GROUP, l = LANE, wp = gl_SubgroupID, o = row * k;
    if (row >= n) { return; }
    float sum = 0.0;
    for (uint i = l; i < k; i += 256u) { sum += w.v[o + i] * w.v[o + i]; }
    part[wp][0] = subgroupAdd(sum);
    barrier();
    sum = 0.0;
    [[unroll]] for (uint i = 0u; i < 8u; i++) { sum += part[i][0]; }
    // (`trellis::scale`)
    float first = max(sqrt(sum / float(k)) * 1.28 / 52.242, 1e-20);
    barrier();
    float cut[TRIES];
    [[unroll]] for (uint t = 0u; t < TRIES; t++) { cut[t] = 0.0; }
    for (uint i = l; i < k; i += 256u) {
        float v = abs(w.v[o + i]), at = first;
        [[unroll]] for (uint t = 0u; t < TRIES; t++) {
            float c = max(v - LAST * at, 0.0);
            cut[t] += c * c;
            at *= 1.1;
        }
    }
    [[unroll]] for (uint t = 0u; t < TRIES; t++) { part[wp][t] = subgroupAdd(cut[t]); }
    barrier();
    if (l != 0u) { return; }
    float at = first, best = 3.4e38, by = first;
    for (uint t = 0u; t < TRIES; t++) {
        float e = float(k) * (ERROR * at) * (ERROR * at);
        for (uint i = 0u; i < 8u; i++) { e += part[i][t]; }
        if (e < best) { best = e; by = at; }
        at *= 1.1;
    }
    s.v[row] = by;
}
