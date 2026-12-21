#version 450
#include "common.glsl"
// Local search over down's codes: as `seek_gu.glsl` without samples, the error is e P e^T + 2 e b
// and `z` [n][512] = e P + b. A subgroup computes a row.
// Grid: ceil(n / 4).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 512;
layout(push_constant) uniform Pc { V4 q; F1 s; V4 z; V4 p; U1 ord; uint n; uint steps; float lo; float hi; };

void main() {
    uint row = GROUP * 4u + gl_SubgroupID, l = gl_SubgroupInvocationID;
    const uint N = K / 128u;
    if (row >= n) { return; }
    float sc = s.v[row];
    vec4 zs[N], qs[N];
    [[unroll]] for (uint j = 0u; j < N; j++) {
        zs[j] = z.v[row * (K / 4u) + j * 32u + l];
        qs[j] = q.v[row * (K / 4u) + j * 32u + l];
    }
    for (uint step = 0u; step < steps; step++) {
        uint i = ord.v[step], a = i >> 2u, j = a >> 5u, c = i & 3u;
        bool mine = (a & 31u) == l;
        vec2 gq = subgroupAdd(mine ? vec2(zs[j][c], qs[j][c]) : vec2(0.0));
        float by = gq.x > 0.0 ? 1.0 : -1.0, to = gq.y + by, h = by * sc;
        if (to < lo || to > hi) { continue; }
        if (h * h * F1(uvec2(p)).v[i * (K + 1u)] - 2.0 * h * gq.x >= 0.0) { continue; }
        if (mine) { qs[j][c] = to; }
        [[unroll]] for (uint b = 0u; b < N; b++) { zs[b] -= h * p.v[i * (K / 4u) + b * 32u + l]; }
    }
    [[unroll]] for (uint j = 0u; j < N; j++) { q.v[row * (K / 4u) + j * 32u + l] = qs[j]; }
}
