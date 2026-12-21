#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "dims.glsl"
#include "rope.glsl"
// The attention's heads from its projections, f16: queries [n][16][256]
// (normalized, rotated, divided by 16), keys (normalized, rotated) and values
// [position][2][256]. These go to up to three places, null where there is none:
// `kc`, `vc` in the order of the positions, `kw`, `vw` a ring of `win` blocks of
// 4 positions, `kr`, `vr` host memory, again in order. The query projection
// `qg` has a query and a gate row per head, [n][16][2][256].
// `pos`: the first position. Grid: x = 16 + 2 + 2 heads less the `skip` first, y = positions.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc {
    V4 qg; V4 k; V4 v; V4 qn; V4 kn; V4 lo; V4 hi; H4 q;
    uvec2 kc; uvec2 vc; uvec2 kw; uvec2 vw; uvec2 kr; uvec2 vr; U1 pos; uint win; uint skip;
};
shared float ss[2];

void put(uvec2 line, uvec2 ring, uvec2 ram, uint p, uint at, f16vec4 a) {
    if (line != uvec2(0u)) { H4(line).v[p * 128u + at] = a; }
    if (ring != uvec2(0u)) { H4(ring).v[p % (win * 4u) * 128u + at] = a; }
    if (ram != uvec2(0u)) { H4(ram).v[p * 128u + at] = a; }
}

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x + skip, i = LANE;
    uint p = pos.v[0] + t;
    if (h >= HQ + 2u) {
        uint g = (h - HQ - 2u) * 64u + i;
        put(vc, vw, vr, p, g, f16vec4(v.v[t * 128u + g]));
        return;
    }
    bool key = h >= HQ;
    uint at = key ? t * 128u + (h - HQ) * 64u : t * HQ * 128u + h * 128u;
    vec4 a = key ? k.v[at + i] : qg.v[at + i];
    ss[gl_SubgroupID] = subgroupAdd(dot(a, a));
    barrier();
    float r = inversesqrt((ss[0] + ss[1]) / 256.0 + EPS);
    a *= r * (key ? kn.v[i] : qn.v[i]);
    if (i < 16u) {
        uint o = i ^ 8u;
        vec4 b = (key ? k.v[at + o] * kn.v[o] : qg.v[at + o] * qn.v[o]) * r;
        a = rope(lo, hi, turn(lo, p), i, a, b);
    }
    if (key) {
        put(kc, kw, kr, p, (h - HQ) * 64u + i, f16vec4(a));
    } else {
        q.v[t * HQ * 64u + h * 64u + i] = f16vec4(a / 16.0);
    }
}
