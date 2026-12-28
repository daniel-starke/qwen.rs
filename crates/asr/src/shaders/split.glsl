#version 450
#include "../../../chat/src/shaders/common.glsl"
#extension GL_KHR_shader_subgroup_clustered : require
// The encoder's projections `x` [n][3][8][160] f16 as `att8.glsl` takes them: `q`, `k` [8][all][160] int8 with their
// scales `qs`, `ks` [8][all], `v` [8][all][160] f16. Queries and keys pass an RMS norm over the head, by `w` [2][160],
// and turn: channel j with j + 80, by the row's place in its piece, whose first row `rows` [n] has; `turns`
// [place][2][80] has cosines and sines. The queries' scales have the scores' 1 / sqrt(160) in them.
// Grid: y = rows.
layout(local_size_x = 320) in;
layout(push_constant) uniform Pc { H4 x; V4 w; V2U rows; V4 turns; U1 q; F1 qs; U1 k; F1 ks; H4 v; uint all; };
// of 8 lanes each, for queries and keys: the squares, and the largest one behind weights and turns
shared vec4 part[40];

float largest(vec4 a) {
    a = abs(a);
    return max(max(a.x, a.y), max(a.z, a.w));
}

uint four(vec4 a) { return pack32(i8vec4(round(a))); }

void main() {
    uint t = gl_WorkGroupID.y, h = LANE / 40u, d = LANE % 40u, at = t * 960u + h * 40u;
    uint row = h * all + t, to = row * 40u + d;
    // the other channel of each pair, with the sign its sine has
    uint e = d < 20u ? d + 20u : d - 20u, c = (t - rows.v[t].x) * 40u + d % 20u;
    vec4 co = turns.v[c], si = turns.v[c + 20u];
    if (d < 20u) { si = -si; }
    vec4 qa = vec4(x.v[at + d]), ka = vec4(x.v[at + 320u + d]);
    vec4 qb = vec4(x.v[at + e]), kb = vec4(x.v[at + 320u + e]);
    vec2 s = subgroupClusteredAdd(vec2(dot(qa, qa), dot(ka, ka)), 8u);
    qa = qa * w.v[d] * co + qb * w.v[e] * si;
    ka = ka * w.v[40u + d] * co + kb * w.v[40u + e] * si;
    vec2 m = subgroupClusteredMax(vec2(largest(qa), largest(ka)), 8u);
    if (LANE % 8u == 0u) { part[LANE / 8u] = vec4(s, m); }
    barrier();
    s = vec2(0.0);
    m = vec2(1e-30);
    [[unroll]] for (uint i = 0u; i < 5u; i++) {
        vec4 p = part[h * 5u + i];
        s += p.xy;
        m = max(m, p.zw);
    }
    q.v[to] = four(qa * (127.0 / m.x));
    k.v[to] = four(ka * (127.0 / m.y));
    v.v[to] = x.v[at + 640u + d];
    if (d == 0u) {
        s = inversesqrt(s / 160.0 + EPS) * m / 127.0;
        qs.v[row] = s.x * 0.0790569415;
        ks.v[row] = s.y;
    }
}
