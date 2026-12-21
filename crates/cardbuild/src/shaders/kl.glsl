#version 450
#include "common.glsl"
// Two rows of logits each, p and q [n][v]: to o [n][2] the KL divergence of q's distribution from
// p's, and 1 where their arg max agrees.
// Grid: n.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { F1 p; F1 q; F1 o; uint v; };

shared vec2 part[8];
shared uvec2 at[8];

void main() {
    uint t = GROUP * v;
    vec2 m = vec2(-1e30);
    for (uint i = LANE; i < v; i += 256u) { m = max(m, vec2(p.v[t + i], q.v[t + i])); }
    part[gl_SubgroupID] = subgroupMax(m);
    barrier();
    m = part[0];
    [[unroll]] for (uint i = 1u; i < 8u; i++) { m = max(m, part[i]); }
    barrier();
    vec2 z = vec2(0.0);
    uvec2 a = uvec2(0xFFFFFFFFu);
    for (uint i = LANE; i < v; i += 256u) {
        vec2 x = vec2(p.v[t + i], q.v[t + i]);
        z += exp(x - m);
        a = min(a, mix(uvec2(0xFFFFFFFFu), uvec2(i), equal(x, m)));
    }
    part[gl_SubgroupID] = subgroupAdd(z);
    at[gl_SubgroupID] = subgroupMin(a);
    barrier();
    z = part[0];
    a = at[0];
    [[unroll]] for (uint i = 1u; i < 8u; i++) { z += part[i]; a = min(a, at[i]); }
    barrier();
    vec2 l = m + log(z);
    float s = 0.0;
    for (uint i = LANE; i < v; i += 256u) {
        float x = p.v[t + i] - l.x;
        s += exp(x) * (x - (q.v[t + i] - l.y));
    }
    part[gl_SubgroupID] = vec2(subgroupAdd(s), 0.0);
    barrier();
    if (LANE == 0u) {
        s = 0.0;
        [[unroll]] for (uint i = 0u; i < 8u; i++) { s += part[i].x; }
        o.v[2u * GROUP] = s;
        o.v[2u * GROUP + 1u] = a.x == a.y ? 1.0 : 0.0;
    }
}
