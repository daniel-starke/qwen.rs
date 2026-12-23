#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// `pl_att.glsl`'s attention for one or a few queries, in two steps. A query's result does not
// depend on how many there are.
//   STEP 0  KEYS keys of one key head, for all queries and the HG query heads that read it, `RT` times
//           16 rows: the sums over these keys alone, of the pages `from` to `to`, so they are read once.
//           Grid: x = HK SEGS (to - from)
//   STEP 1  adds these to the sums of the pages before, for one query head. With `last` the sums
//           become the means. Grid: x = HQ, y = queries
//   s [HK][MANY][queries * HG][256] f32, ms [HK][MANY][queries * HG]: their largest score and the
//   sum of the weights; st [queries][HQ]: the same of all pages so far, whose sums are in `o`.
// The sums go from page to page whatever `from` and `to` are, so they do not depend on where the
// pages are.
layout(constant_id = 0) const uint HK = 4;
// keys of a workgroup: 64 or 128; pages of a round at most
layout(constant_id = 2) const uint KEYS = 128;
layout(constant_id = 3) const uint ROUND = 2;
const uint G = HQ / HK;
#include "pages.glsl"
// rows of a key head: those of 8 queries
const uint SEGS = PG / KEYS, MANY = ROUND * SEGS, LINES = 8u * G;
#if STEP == 0
#define SUMS F1
#else
#define SUMS V4
#endif
layout(push_constant) uniform Pc {
    H4 q; Tab tab; V4 o; SUMS s; V2 ms; V2 st; U1 pos; uint from; uint to; uint last; uint n;
};
#if STEP == 0
layout(local_size_x = 128) in;
layout(constant_id = 1) const uint RT = 1;
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define IA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define IB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// tiles of keys: of the workgroup, of a subgroup; keys that a lane weighs for a query
const uint KT = KEYS / 16u, KS = KT / 4u, KL = KEYS / 8u;
// 16 queries, rows of 256; their scores [KEYS][16]; the weights times the values' scales [16][KEYS]
shared f16vec4 qs[16u * 64u];
shared float score[KEYS * 16u];
shared float16_t pv[16u * KEYS];

void main() {
    uint g = gl_WorkGroupID.x % HK, seg = gl_WorkGroupID.x / HK, i = LANE, sg = gl_SubgroupID;
    uint first = from * PG + seg * KEYS, p0 = pos.v[0], rows = n * G;
    if (first >= p0 + n) { return; }
    uint64_t page = tab.v[first / PG];
    B1 k = B1(page), v = B1(page + VALS);
    F1 sk = F1(page + SCALES);
    uint r0 = g * PG + first % PG, to_s = (g * MANY + seg) * LINES;
    IA a[KS * 16u];
    [[unroll]] for (uint t = 0u; t < KS; t++) {
        [[unroll]] for (uint d = 0u; d < 16u; d++) {
            coopMatLoad(a[t * 16u + d], k.v, (r0 + (sg * KS + t) * 16u) * 256u + d * 16u, 256u, RM);
        }
    }
    IB b[KT * 4u];
    [[unroll]] for (uint t = 0u; t < KT; t++) {
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            coopMatLoad(b[t * 4u + c], v.v, values_at(r0 / 16u + t, sg * 64u + c * 16u), 64u, CM);
        }
    }
    float by[KL], vs[KL];
    [[unroll]] for (uint e = 0u; e < KL; e++) {
        uint c = r0 + i % 8u * KL + e;
        by[e] = sk.v[c];
        vs[e] = sk.v[ROWS + c];
    }
    uint w = i / 8u, k0 = i % 8u * KL;
    [[unroll]] for (uint r = 0u; r < RT; r++) {
        if (i < 64u) {
            [[unroll]] for (uint j = 0u; j < 16u; j++) {
                uint e = r * 16u + j;
                qs[j * 64u + i] = e < rows ? q.v[(e / G * HQ + g * G + e % G) * 64u + i] : f16vec4(0.0);
            }
        }
        barrier();
        ACC y[KS];
        [[unroll]] for (uint t = 0u; t < KS; t++) { y[t] = ACC(0.0); }
        [[unroll]] for (uint d = 0u; d < 16u; d++) {
            BM c;
            coopMatLoad(c, qs, d * 4u, 64u, CM);
            [[unroll]] for (uint t = 0u; t < KS; t++) { y[t] = coopMatMulAdd(AM(a[t * 16u + d]), c, y[t]); }
        }
        [[unroll]] for (uint t = 0u; t < KS; t++) { coopMatStore(y[t], score, (sg * KS + t) * 256u, 16u, RM); }
        barrier();
        // eight lanes a query
        float x[KL], m = -1e30, sum = 0.0;
        [[unroll]] for (uint e = 0u; e < KL; e++) {
            bool on = first + k0 + e <= p0 + (r * 16u + w) / G;
            x[e] = on ? score[(k0 + e) * 16u + w] * by[e] : -1e30;
            m = max(m, x[e]);
        }
        m = subgroupClusteredMax(m, 8u);
        [[unroll]] for (uint e = 0u; e < KL; e++) {
            precise float z = exp(x[e] - m);
            sum += z;
            pv[w * KEYS + k0 + e] = float16_t(z * vs[e]);
        }
        sum = subgroupClusteredAdd(sum, 8u);
        if (k0 == 0u && r * 16u + w < rows) { ms.v[to_s + r * 16u + w] = vec2(m, sum); }
        barrier();
        ACC o[4];
        [[unroll]] for (uint c = 0u; c < 4u; c++) { o[c] = ACC(0.0); }
        [[unroll]] for (uint t = 0u; t < KT; t++) {
            AM z;
            coopMatLoad(z, pv, t * 16u, KEYS, RM);
            [[unroll]] for (uint c = 0u; c < 4u; c++) { o[c] = coopMatMulAdd(z, BM(b[t * 4u + c]), o[c]); }
        }
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            coopMatStore(o[c], s.v, (to_s + r * 16u) * 256u + sg * 64u + c * 16u, 256u, RM);
        }
        barrier();
    }
}
#else
// A quarter of the workgroup has the 256 columns for a quarter of a page's segments.
layout(local_size_x = 256) in;
const uint PART = SEGS / 4u;
shared float best[SEGS + 1u], size[SEGS + 1u];
shared vec4 part[256];
shared float top[8];

void main() {
    uint y = gl_WorkGroupID.y, h = gl_WorkGroupID.x, l = LANE, i = l % 64u, p = pos.v[0] + y;
    uint to_o = (y * HQ + h) * 64u + i, mine = h / G * MANY, line = y * G + h % G;
    vec2 all = vec2(-1e30, 0.0);
    vec4 a = vec4(0.0);
    if (from > 0u) {
        all = st.v[y * HQ + h];
        a = o.v[to_o];
    }
    for (uint g = from; g < to && g * PG <= p; g++) {
        uint j0 = mine + (g - from) * SEGS, n = min((p - g * PG) / KEYS + 1u, SEGS);
        vec2 b = vec2(-1e30, 0.0);
        if (l < n) { b = ms.v[(j0 + l) * LINES + line]; }
        float m = subgroupMax(b.x);
        if (gl_SubgroupInvocationID == 0u) { top[gl_SubgroupID] = m; }
        // (loads of all segments first: each would be waited for)
        vec4 c[PART];
        [[unroll]] for (uint j = 0u; j < PART; j++) {
            uint e = l / 64u * PART + j;
            c[j] = e < n ? s.v[((j0 + e) * LINES + line) * 64u + i] : vec4(0.0);
        }
        barrier();
        m = all.x;
        [[unroll]] for (uint j = 0u; j < 8u; j++) { m = max(m, top[j]); }
        if (l < SEGS) {
            precise float f = exp(b.x - m);
            best[l] = f;
            size[l] = b.y * f;
        }
        barrier();
        precise float f = exp(all.x - m), z = 0.0;
        precise vec4 x = vec4(0.0);
        [[unroll]] for (uint j = 0u; j < PART; j++) { x = fma(c[j], vec4(best[l / 64u * PART + j]), x); }
        part[l] = x;
        z = subgroupAdd(l < SEGS ? size[l] : 0.0);
        barrier();
        if (gl_SubgroupInvocationID == 0u) { top[gl_SubgroupID] = z; }
        x = part[i] + part[64u + i];
        x += part[128u + i] + part[192u + i];
        a = fma(a, vec4(f), x);
        barrier();
        z = all.y * f;
        [[unroll]] for (uint j = 0u; j < 8u; j++) { z += top[j]; }
        all = vec2(m, z);
        barrier();
    }
    if (last == 0u && l == 0u) { st.v[y * HQ + h] = all; }
    if (l < 64u) { o.v[to_o] = last == 0u ? a : a / all.y; }
}
#endif
