#version 450
#extension GL_KHR_shader_subgroup_shuffle : require
#include "../../../chat/src/shaders/common.glsl"
// The projections of a block's attention, `y` [n][3][4096] f32 (q, k, v of 32
// heads of 128), as `dit_att.glsl` takes them: `q` at row `t` of [32][qs][144],
// `k`, `v` at row `kr + t` of [32][ks][144], f16. Queries and keys get their
// RMSNorm (`nw` [2][128]: q's, k's weight) and turn by `cs` [pos][2][64]
// (cosines, sines of adjacent pairs) at position `p0 + t`; the queries carry
// the scores' 1 / sqrt(128). Channel 128 of the values is 1, so the products
// with the weights end with their sum; channels 129-143 are 0. Rows from `n`
// on are 0 (the attention's padding).
// Grid: x = heads, y = rows (a multiple of 16).
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 y; F1 nw; F1 cs; H1 q; H1 k; H1 v; uint n; uint qs; uint ks; uint kr; uint p0; float eps; };
shared vec2 part[4];

void main() {
    uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, d = LANE;
    uint qo = (h * qs + t) * 144u, ko = (h * ks + kr + t) * 144u;
    if (d < 16u) {
        q.v[qo + 128u + d] = float16_t(0.0);
        k.v[ko + 128u + d] = float16_t(0.0);
        v.v[ko + 128u + d] = float16_t(d == 0u && t < n ? 1.0 : 0.0);
    }
    if (t >= n) {
        q.v[qo + d] = float16_t(0.0);
        k.v[ko + d] = float16_t(0.0);
        v.v[ko + d] = float16_t(0.0);
        return;
    }
    uint at = t * 12288u + h * 128u + d;
    float a = y.v[at], b = y.v[at + 4096u];
    float sa = subgroupAdd(a * a), sb = subgroupAdd(b * b);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = vec2(sa, sb); }
    barrier();
    vec2 s = part[0] + part[1] + part[2] + part[3];
    a *= inversesqrt(s.x / 128.0 + eps) * nw.v[d];
    b *= inversesqrt(s.y / 128.0 + eps) * nw.v[128u + d];
    float a2 = subgroupShuffleXor(a, 1u), b2 = subgroupShuffleXor(b, 1u);
    uint p = (p0 + t) * 128u + d / 2u;
    float c = cs.v[p], si = cs.v[p + 64u];
    // (x0, x1) -> (x0 c - x1 s, x0 s + x1 c)
    float ra = (d & 1u) == 0u ? a * c - a2 * si : a2 * si + a * c;
    float rb = (d & 1u) == 0u ? b * c - b2 * si : b2 * si + b * c;
    q.v[qo + d] = float16_t(ra * 0.08838834764831845);
    k.v[ko + d] = float16_t(rb);
    v.v[ko + d] = float16_t(y.v[at + 8192u]);
}
