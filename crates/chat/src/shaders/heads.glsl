#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "dims.glsl"
#include "rope.glsl"
#include "kv.glsl"
// The attention's heads from its projections: queries [n][16][256] f16
// (normalized, rotated, divided by 16), keys (normalized, rotated) and values
// as `kv.glsl` says. These go to up to two places, null where there is none:
// `kc`, `vc` in the order of the positions, `kw`, `vw` a ring of `win` blocks.
// `km` [2][256]: what is taken off the keys. It is the same for all of a head, so it adds the same to all scores
// of a query, which the softmax does not see.
// With -DQ8, for a piece's attention (`att_t.glsl`), the queries are int8, for each a scale behind those of the `n`
// positions up to the next multiple of 16.
// The query projection `qg` has a query and a gate row per head, [n][16][2][256].
// `pos`: the first position. Grid: x = 16 + 2 + 2 heads less the `skip` first, y = positions.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc {
    V4 qg; V4 k; V4 v; V4 qn; V4 kn; V4 lo; V4 hi; H4 q;
    uvec2 kc; uvec2 vc; uvec2 kw; uvec2 vw; U1 pos; V4 km; uint win; uint skip;
#ifdef Q8
    uint n;
#endif
};
shared float ss[2];

// Head `g` of the keys, or of the `values`, of position `p`: its elements and their scale.
void put(uvec2 ks, uvec2 vs, uint p, uint g, bool values, i8vec4 c, float s) {
    if (ks == uvec2(0u)) { return; }
    uint i = LANE, b = p / 4u, r = p % 4u;
    if (values) {
        [[unroll]] for (uint e = 0u; e < 4u; e++) { B1(vs).v[((b * 2u + g) * 256u + i * 4u + e) * 4u + r] = c[e]; }
    } else {
        U1(ks).v[(p * 2u + g) * 64u + i] = pack32(c);
    }
    if (i == 0u) { F1(scales_at(uint64_t(U1(ks)), uint64_t(U1(vs)))).v[(b * 4u + (values ? 2u : 0u) + g) * 4u + r] = s; }
}

// The scale of a row of int8, of which the lane has `a`.
float scale_of(vec4 a) {
    vec4 b = abs(a);
    float m = subgroupMax(max(max(b.x, b.y), max(b.z, b.w)));
    barrier();
    ss[gl_SubgroupID] = m;
    barrier();
    return max(max(ss[0], ss[1]), 1e-20) / 127.0;
}

void store(uint p, uint g, bool values, vec4 a) {
    float s = scale_of(a);
    i8vec4 c = i8vec4(roundEven(a / s));
    put(kc, vc, p, g, values, c, s);
    put(kw, vw, p % (win * 4u), g, values, c, s);
}

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x + skip, i = LANE;
    uint p = pos.v[0] + t;
    if (h >= HQ + 2u) {
        uint g = h - HQ - 2u;
        store(p, g, true, v.v[t * 128u + g * 64u + i]);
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
        store(p, h - HQ, false, a - km.v[(h - HQ) * 64u + i]);
    } else {
#ifdef Q8
        a /= 16.0;
        float s = scale_of(a);
        U1(uvec2(q)).v[(t * HQ + h) * 64u + i] = pack32(i8vec4(roundEven(a / s)));
        if (i == 0u) { F1(uvec2(q)).v[(n + 15u) / 16u * 16u * HQ * 64u + t * HQ + h] = s; }
#else
        q.v[t * HQ * 64u + h * 64u + i] = f16vec4(a / 16.0);
#endif
    }
}
