#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "dims.glsl"
#include "place.glsl"
#include "kv.glsl"
// `att_t.glsl`'s attention for one or a few queries, where its few workgroups
// leave the card idle: three steps of many small workgroups, scores and
// probabilities in a buffer.
//   STEP 0  scores of one block (4 keys) x the 8 heads of a key / value head a subgroup.
//           Grid: x = 2 * 520 / SG, y = queries
//   STEP 1  softmax of one head. Grid: x = 16, y = queries
//   STEP 2  128 value columns of HP heads, every 16 SPLIT-th block a
//           subgroup, a sum of each workgroup's subgroups. Grid: x = PER *
//           SPLIT, y = queries
//   STEP 3  the SPLIT sums of STEP 2 in order. Grid: x = PER, y = queries
//   s [Q][16 heads][520 blocks][4]
// Keys and values are in blocks (`kv.glsl`), these where `place` says, in host memory by `kr`, `vr`. `n`: queries.
#define BLK 520u
// layers.rs's ATT_SPLIT
#define SPLIT 8u
// where STEP 2's sums start in `s`, in vec4: after the scores of 8 queries
#define SUMS (8u * HQ * BLK)
// heads of a workgroup's values: all of a key / value head's or a part, so that
// they fit shared memory
layout(constant_id = 1) const uint HP = 8;
// halves of the value columns, parts of the heads, key / value heads
const uint PER = 2u * (HG / HP) * 2u;
#if STEP == 0
layout(local_size_x = 256) in;
#elif STEP < 3
layout(local_size_x = 512) in;
#endif
layout(push_constant) uniform Pc {
    V2U k; U4 v; H4 qq; U1 sel; V4 o; V4 s; U1 pos; U1 tab; V2U kr; U4 vr; uint win; uint n;
};

// first key of entry `e` of query y's blocks, ~0 = none
uint block(uint e, uint y, uint t) {
    uint nb = min((t + 1u) / 4u, 512u);
    if (e > nb) { return ~0u; }
    uint b = e == nb ? (t + 1u) / 4u : (t + 1u) / 4u > 512u ? sel.v[y * 512u + e] : e;
    return b * 4u > t ? ~0u : b * 4u;
}

// The keys, values and scales of the same key's block, in VRAM or in host memory, and which block it is there.
uint block_at(uint p, out V2U ks, out U4 vs, out V4 sc) {
    uint b = place(tab, p / 4u, (pos.v[0] + n - 1u) / 4u, win);
    bool far = (b & FAR) != 0u;
    ks = V2U(far ? uvec2(kr) : uvec2(k));
    vs = U4(far ? uvec2(vr) : uvec2(v));
    sc = V4(scales_at(uint64_t(ks), uint64_t(vs)));
    return b & ~FAR;
}

#if STEP == 0
void main() {
    uint y = gl_WorkGroupID.y, t = pos.v[0] + y, l = gl_SubgroupInvocationID;
    uint i = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID, g = i / BLK, e = i % BLK;
    uint p = block(e, y, t);
    vec4 a[HG];
    if (p == ~0u) {
        [[unroll]] for (uint h = 0u; h < HG; h++) { a[h] = vec4(-1e30); }
    } else {
        [[unroll]] for (uint h = 0u; h < HG; h++) { a[h] = vec4(0.0); }
        V2U kk;
        U4 vv;
        V4 sc;
        uint b = block_at(p, kk, vv, sc);
        f16vec4 kv[4][2];
        [[unroll]] for (uint j = 0u; j < 4u; j++) { load8(kk, ((b * 4u + j) * 2u + g) * 32u + l, kv[j]); }
        vec4 ks = sc.v[b * 4u + g];
        bvec4 live = lessThanEqual(uvec4(p) + uvec4(0u, 1u, 2u, 3u), uvec4(t));
        [[unroll]] for (uint h = 0u; h < HG; h++) {
            uint qb = ((y * 2u + g) * HG + h) * 64u + l * 2u;
            vec4 q0 = vec4(qq.v[qb]), q1 = vec4(qq.v[qb + 1u]);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                a[h][j] = dot(q0, vec4(kv[j][0])) + dot(q1, vec4(kv[j][1]));
            }
            a[h] = mix(vec4(-1e30), subgroupAdd(a[h]) * ks, live);
        }
    }
    if (l < HG) { s.v[((y * 2u + g) * HG + l) * BLK + e] = a[l]; }
}
#elif STEP == 1
shared float red[16];
void main() {
    uint y = gl_WorkGroupID.y, i = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint at = (y * HQ + gl_WorkGroupID.x) * BLK;
    // entry 512, the incomplete block, goes to the first lane
    vec4 a = s.v[at + i], b = i == 0u ? s.v[at + 512u] : vec4(-1e30);
    vec4 m4 = max(a, b);
    float m = subgroupMax(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (subgroupElect()) { red[sg] = m; }
    barrier();
    [[unroll]] for (uint j = 0u; j < 16u; j++) { m = max(m, red[j]); }
    barrier();
    a = exp(a - m);
    b = exp(b - m);
    float z = subgroupAdd(dot(a + b, vec4(1.0)));
    if (subgroupElect()) { red[sg] = z; }
    barrier();
    z = 0.0;
    [[unroll]] for (uint j = 0u; j < 16u; j++) { z += red[j]; }
    s.v[at + i] = a / z;
    if (i == 0u) { s.v[at + 512u] = b / z; }
}
#elif STEP == 2
shared vec4 part[16u * HP * 32u];
void main() {
    uint y = gl_WorkGroupID.y, t = pos.v[0] + y, l = gl_SubgroupInvocationID;
    uint x = gl_WorkGroupID.x % PER, sp = gl_WorkGroupID.x / PER;
    uint g = x / (PER / 2u), h0 = x / 2u % (HG / HP) * HP, c = (x & 1u) * 32u + l, sg = gl_SubgroupID;
    vec4 a[HP];
    [[unroll]] for (uint h = 0u; h < HP; h++) { a[h] = vec4(0.0); }
    for (uint e = sp * 16u + sg; e <= min((t + 1u) / 4u, 512u); e += 16u * SPLIT) {
        uint p = block(e, y, t);
        if (p == ~0u) { continue; }
        V2U kk;
        U4 vv;
        V4 sc;
        uint b = block_at(p, kk, vv, sc);
        // (columns by positions, turned)
        f16vec4 x[4];
        load16(vv, (b * 2u + g) * 64u + c, x);
        mat4 w = transpose(mat4(vec4(x[0]), vec4(x[1]), vec4(x[2]), vec4(x[3])));
        vec4 vs = sc.v[b * 4u + 2u + g];
        [[unroll]] for (uint h = 0u; h < HP; h++) {
            vec4 pr = s.v[((y * 2u + g) * HG + h0 + h) * BLK + e] * vs;
            [[unroll]] for (uint j = 0u; j < 4u; j++) { a[h] = fma(w[j], vec4(pr[j]), a[h]); }
        }
    }
    [[unroll]] for (uint h = 0u; h < HP; h++) { part[(sg * HP + h) * 32u + l] = a[h]; }
    barrier();
    if (sg < HP) {
        vec4 z = vec4(0.0);
        [[unroll]] for (uint j = 0u; j < 16u; j++) { z += part[(j * HP + sg) * 32u + l]; }
        s.v[SUMS + ((y * SPLIT + sp) * PER + x) * (HP * 32u) + sg * 32u + l] = z;
    }
}
#else
// (an invocation for a vec4 of each of the HP heads)
layout(local_size_x_id = 0) in;
void main() {
    uint y = gl_WorkGroupID.y, x = gl_WorkGroupID.x, i = gl_LocalInvocationID.x;
    uint g = x / (PER / 2u), c = (x & 1u) * 32u + i % 32u, h = x / 2u % (HG / HP) * HP + i / 32u;
    vec4 z = vec4(0.0);
    [[unroll]] for (uint sp = 0u; sp < SPLIT; sp++) { z += s.v[SUMS + ((y * SPLIT + sp) * PER + x) * (HP * 32u) + i]; }
    o.v[((y * 2u + g) * HG + h) * 64u + c] = z;
}
#endif
