#version 450
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
#include "../../../chat/src/shaders/common.glsl"
// The projections of a block's attention, `y` [n][3][4096] f32, with HY f16 (q, k, v of 32
// heads of 128), as `dit_att.glsl` takes them: at row `kr + t` of `q` [32][qs][128] and of
// `k`, `v` [32][ks][128], f16. Queries and keys get their
// RMSNorm (`nw` [2][128]: q's, k's weight) and turn by `cs` [pos][2][64]
// (cosines, sines of adjacent pairs) at position `p0 + t`; the queries carry
// the scores' 1 / sqrt(128). Rows from `n` on are 0 (the attention's padding).
// With I8 queries and keys are int8 with a scale a row, [32][qs] f32 behind the rows, their
// 128 channels transformed by a Hadamard matrix: that leaves their products as they are, and
// a few large channels do not take the others' digits.
// Grid: x = heads, y = rows (a multiple of 16).
layout(local_size_x = 128) in;
#ifdef HY
#define Y H1
#else
#define Y F1
#endif
#ifdef I8
#define Q U1
#else
#define Q H1
#endif
layout(push_constant) uniform Pc { Y y; F1 nw; F1 cs; Q q; Q k; H1 v; uint n; uint qs; uint ks; uint kr; uint p0; float eps; };
shared vec2 part[4];
#ifdef I8
#include "rows8.glsl"
#endif

void main() {
    uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, d = LANE;
    uint qr = h * qs + kr + t, vr = h * ks + kr + t;
    if (t >= n) {
        v.v[vr * 128u + d] = float16_t(0.0);
#ifdef I8
        if (d < 32u) {
            q.v[qr * 32u + d] = 0u;
            k.v[vr * 32u + d] = 0u;
        }
        if (d == 0u) {
            q.v[gl_NumWorkGroups.x * qs * 32u + qr] = 0u;
            k.v[gl_NumWorkGroups.x * ks * 32u + vr] = 0u;
        }
#else
        q.v[qr * 128u + d] = float16_t(0.0);
        k.v[vr * 128u + d] = float16_t(0.0);
#endif
        return;
    }
    uint at = t * 12288u + h * 128u + d;
    float a = float(y.v[at]), b = float(y.v[at + 4096u]);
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
    vec2 r = vec2((d & 1u) == 0u ? a * c - a2 * si : a2 * si + a * c, (d & 1u) == 0u ? b * c - b2 * si : b2 * si + b * c);
    r.x *= 0.08838834764831845;
    v.v[vr * 128u + d] = float16_t(y.v[at + 8192u]);
#ifdef I8
    uvec2 w = rows8(r);
    if ((d & 3u) == 0u) {
        q.v[qr * 32u + d / 4u] = w.x;
        k.v[vr * 32u + d / 4u] = w.y;
    }
    if (d == 0u) {
        q.v[gl_NumWorkGroups.x * qs * 32u + qr] = floatBitsToUint(r.x);
        k.v[gl_NumWorkGroups.x * ks * 32u + vr] = floatBitsToUint(r.y);
    }
#else
    q.v[qr * 128u + d] = float16_t(r.x);
    k.v[vr * 128u + d] = float16_t(r.y);
#endif
}
