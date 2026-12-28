#version 450
#include "common.glsl"
// Attention weights in place: row t of `s` [n][n] holds a query's products with all keys; softmax
// of them over ROOT (that of a head's width) for the keys whose bit is set in row t of
// `mask` [n][ceil(n / 32)], 0 for the others. Without a mask `s` has the rows of the queries from
// `t0` on, and a query sees the keys up to its own; with ALL for `t0` it sees all keys,
// and `mask` is the number of queries. With a WINDOW a query of the second kind sees that many keys,
// its own the last.
// Grid: the queries.
layout(local_size_x = 256) in;
layout(constant_id = 0) const float ROOT = 16.0;
layout(constant_id = 1) const uint WINDOW = 0;
layout(push_constant) uniform Pc { F1 s; U1 mask; uint n; uint t0; };

const uint ALL = 0xffffffffu;

bool seen(uint t, uint i, uint mw) {
    if (t0 == ALL) { return true; }
    if (uvec2(mask) == uvec2(0u)) { return i <= t0 + t && (WINDOW == 0u || t0 + t - i < WINDOW); }
    return (mask.v[t * mw + i / 32u] >> (i & 31u) & 1u) != 0u;
}

shared float part[8];

void main() {
    uint t = GROUP, l = LANE, mw = (n + 31u) / 32u;
    if (t0 == ALL ? t >= uvec2(mask).x : t0 + t >= n) { return; }
    float most = -1e30;
    for (uint i = l; i < n; i += 256u) {
        if (seen(t, i, mw)) { most = max(most, s.v[t * n + i]); }
    }
    part[gl_SubgroupID] = subgroupMax(most);
    barrier();
    most = part[0];
    [[unroll]] for (uint i = 1u; i < 8u; i++) { most = max(most, part[i]); }
    barrier();
    float sum = 0.0;
    for (uint i = l; i < n; i += 256u) {
        bool on = seen(t, i, mw);
        float d = (s.v[t * n + i] - most) / ROOT, p = on && d >= -50.0 ? exp(d) : 0.0;
        s.v[t * n + i] = p;
        sum += p;
    }
    part[gl_SubgroupID] = subgroupAdd(sum);
    barrier();
    sum = 0.0;
    [[unroll]] for (uint i = 0u; i < 8u; i++) { sum += part[i]; }
    for (uint i = l; i < n; i += 256u) { s.v[t * n + i] /= sum; }
}
