#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "dims.glsl"
#include "rope.glsl"
// `heads.glsl` for attention that reads all keys, HK heads of them: queries [n][HQ][256]
// (normalized, rotated, divided by 16) to `q`, f16, keys (normalized, rotated) and values to the
// pages of `tab` (`pages.glsl`), int8 with a scale per row, and to a second
// place if `also` has one for the page. The query projection `qg` has a query and a gate row per head,
// [n][HQ][2][256]. `pos`: the first position. With -DTEXT a position's three coordinates are its number.
// Grid: x = HQ + 2 HK heads, y = positions.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint HK = 4;
#include "pages.glsl"
layout(push_constant) uniform Pc {
    V4 qg; V4 k; V4 v; V4 qn; V4 kn; V4 lo; V4 hi; H4 q; Tab tab; Tab also; U1 pos;
};
shared float ss[2];

// Row `r` of the keys, or of the `values`, of position `p`.
void store(uint p, uint h, bool values, vec4 a) {
    vec4 b = abs(a);
    float m = subgroupMax(max(max(b.x, b.y), max(b.z, b.w)));
    barrier();
    ss[gl_SubgroupID] = m;
    barrier();
    float s = max(max(ss[0], ss[1]), 1e-20) / 127.0;
    uint64_t page = tab.v[p / PG];
    uint r = h * PG + p % PG, i = LANE;
    i8vec4 c = i8vec4(roundEven(a / s));
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        if (j == 1u) { page = also.v[p / PG]; }
        if (page != 0ul) {
            if (values) {
                [[unroll]] for (uint e = 0u; e < 4u; e++) { B1(page + VALS).v[value_at(r, i * 4u + e)] = c[e]; }
            } else {
                U1(page).v[r * 64u + i] = pack32(c);
            }
            if (i == 0u) { F1(page + SCALES).v[(values ? ROWS : 0u) + r] = s; }
        }
    }
}

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x, i = LANE, p = pos.v[0] + t;
    if (h >= HQ + HK) {
        h -= HQ + HK;
        store(p, h, true, v.v[(t * HK + h) * 64u + i]);
        return;
    }
    bool key = h >= HQ;
    uint at = key ? (t * HK + h - HQ) * 64u : (t * HQ + h) * 128u;
    vec4 a = key ? k.v[at + i] : qg.v[at + i];
    ss[gl_SubgroupID] = subgroupAdd(dot(a, a));
    barrier();
    float r = inversesqrt((ss[0] + ss[1]) / 256.0 + EPS);
    a *= r * (key ? kn.v[i] : qn.v[i]);
    if (i < 16u) {
        uint o = i ^ 8u;
        vec4 b = (key ? k.v[at + o] * kn.v[o] : qg.v[at + o] * qn.v[o]) * r;
#ifdef TEXT
        a = rope(lo, hi, uvec3(p), i, a, b);
#else
        a = rope(lo, hi, turn(lo, p), i, a, b);
#endif
    }
    if (key) {
        store(p, h - HQ, false, a);
    } else {
        q.v[(t * HQ + h) * 64u + i] = f16vec4(a / 16.0);
    }
}
