#version 450
#include "common.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// The DFlash2 drafter's heads of 128: queries [n][HQ][128] (normalized, rotated, divided by
// sqrt(128)) to `qo`, keys (normalized, rotated) and values to `kc` and `vc`, f16, which are rings
// [HK][RING][128] of the last positions. Head `first` on: the queries, the key heads, the value heads.
// Dimensions i and i + 64 turn by the position times b^(-i / 64), b the drafter's base, from two tables as
// in `rope.glsl`, [1024][32]: 16 vec4 of cosines, 16 of sines. `pos`: the first row's position.
// With -DTREE the rows may be a tree (`tree.glsl`).
// Grid: x = heads, y = positions.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint HQ = 32;
layout(constant_id = 1) const uint HK = 8;
layout(constant_id = 2) const uint RING = 2304;
#ifdef TREE
#include "tree.glsl"
#endif
layout(push_constant) uniform Pc {
    V4 q; V4 k; V4 v; V4 qn; V4 kn; V4 lo; V4 hi; H4 qo; H4 kc; H4 vc; U1 pos; uint first;
#ifdef TREE
    Tree tree;
#endif
};

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x + first, i = gl_SubgroupInvocationID;
    uint p = pos.v[0] + t, slot = p % RING;
#ifdef TREE
    p = pos.v[0] + depth_of(tree, t);
#endif
    if (h >= HQ + HK) {
        h -= HQ + HK;
        vc.v[(h * RING + slot) * 32u + i] = f16vec4(v.v[(t * HK + h) * 32u + i]);
        return;
    }
    bool key = h >= HQ;
    vec4 a = key ? k.v[(t * HK + h - HQ) * 32u + i] : q.v[(t * HQ + h) * 32u + i];
    a *= inversesqrt(subgroupAdd(dot(a, a)) / 128.0 + EPS) * (key ? kn.v[i] : qn.v[i]);
    vec4 b = subgroupShuffleXor(a, 16u);
    uint j = i & 15u, pl = (p & 1023u) * 32u + j, ph = (p >> 10u) * 32u + j;
    vec4 c0 = lo.v[pl], s0 = lo.v[pl + 16u], c1 = hi.v[ph], s1 = hi.v[ph + 16u];
    vec4 c = c0 * c1 - s0 * s1, s = s0 * c1 + c0 * s1;
    a = i < 16u ? a * c - b * s : a * c + b * s;
    if (key) {
        kc.v[((h - HQ) * RING + slot) * 32u + i] = f16vec4(a);
    } else {
        qo.v[(t * HQ + h) * 32u + i] = f16vec4(a * inversesqrt(128.0));
    }
}
