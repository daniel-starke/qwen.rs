#version 450
#include "common.glsl"
#include "dims.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// `pl_heads.glsl` for heads of 128 whose queries and keys are normalized without weights, and, with
// TURN, rotated by their position, the first half of a head with the second. The queries `q0`
// [n][HQ][128], times what the model has for them and by the root of 128, go to `q`, int8, their scales
// behind them, from the next multiple of 16 rows on; the keys,
// `k` + `k2` [n][HK][128], and the values to the pages of `tab`, int8 with a scale per row, and to a
// second place if `also` has one for the page. (The matrices of both have a second code each, whose
// products are apart.) `pos`: the first position. `lo`, `hi`: the cosines [16] and sines [16] of the
// positions up to 1024, and of the multiples of 1024: computed here, the angles would be imprecise.
// `tree`: how the rows follow each other, or 0. A subgroup has a head. Grid: x = (HQ + 2 HK heads) / 4, rounded up, y = positions.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint HK = 2;
layout(constant_id = 1) const bool TURN = true;
#include "pages.glsl"
#include "tree.glsl"
layout(push_constant) uniform Pc {
    V4 q0; V4 k; V4 k2; V4 v; V4 v2; V4 lo; V4 hi; U1 q; Tab tab; Tab also; U1 pos; Tree tree;
};
const float SCALE = QUERY / 11.313708498984761;

// The row `a` as int8, and its scale.
i8vec4 rounded(vec4 a, out float s) {
    vec4 b = abs(a);
    s = max(subgroupMax(max(max(b.x, b.y), max(b.z, b.w))), 1e-20) / 127.0;
    return i8vec4(roundEven(a / s));
}

// Row `h` of the keys, or of the `values`, to the place of position `p`.
void store(uint p, uint h, bool values, vec4 a) {
    float s;
    i8vec4 c = rounded(a, s);
    uint r = h * PG + p % PG, i = gl_SubgroupInvocationID;
    uint64_t page[2] = uint64_t[2](tab.v[p / PG], also.v[p / PG]);
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        if (page[j] != 0ul) {
            if (values) {
                [[unroll]] for (uint e = 0u; e < 4u; e++) { B1(page[j] + VALS).v[value_at(r, i * 4u + e)] = c[e]; }
            } else {
                U1(page[j]).v[r * 32u + i] = pack32(c);
            }
            if (i == 0u) { F1(page[j] + SCALES).v[(values ? ROWS : 0u) + r] = s; }
        }
    }
}

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x * 4u + gl_SubgroupID, i = gl_SubgroupInvocationID;
    uint to = pos.v[0] + t;
    if (h >= HQ + 2u * HK) { return; }
    if (h >= HQ + HK) {
        h -= HQ + HK;
        uint at = (t * HK + h) * 32u + i;
        store(to, h, true, v.v[at] + v2.v[at]);
        return;
    }
    bool key = h >= HQ;
    uint at = key ? (t * HK + h - HQ) * 32u : (t * HQ + h) * 32u;
    vec4 a = key ? k.v[at + i] + k2.v[at + i] : q0.v[at + i];
    a *= inversesqrt(subgroupAdd(dot(a, a)) / 128.0 + EPS);
    if (TURN) {
        uint p = pos.v[0] + depth_of(tree, t), j = i & 15u, pl = (p & 1023u) * 32u + j, ph = (p >> 10u) * 32u + j;
        vec4 b = subgroupShuffleXor(a, 16u);
        vec4 c0 = lo.v[pl], s0 = lo.v[pl + 16u], c1 = hi.v[ph], s1 = hi.v[ph + 16u];
        vec4 c = c0 * c1 - s0 * s1, s = s0 * c1 + c0 * s1;
        a = i < 16u ? a * c - b * s : a * c + b * s;
    }
    if (key) {
        store(to, h - HQ, false, a);
    } else {
        float s;
        uint r = t * HQ + h, all = (gl_NumWorkGroups.y + 15u) / 16u * 16u * HQ;
        q.v[r * 32u + i] = pack32(rounded(a * SCALE, s));
        if (i == 0u) { F1(q).v[all * 32u + r] = s; }
    }
}
