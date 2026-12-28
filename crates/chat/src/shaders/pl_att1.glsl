#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// `pl_att.glsl`'s attention for one or a few queries, in two steps. A query's result does not
// depend on how many there are.
// With -DWINDOW a query sees the last WIN keys only, whatever `from`, `to` and `last` say.
//   STEP 0  KEYS keys of one key head, for 16 rows of the queries and the G query heads that read it:
//           the sums over these keys alone, of the pages `from` to `to`.
//           Grid: x = HK SEGS (to - from), or HK MANY for a window, y = queries * G / 16, rounded up
//   STEP 1  adds these to the sums of the pages before, for one query head. With `last` the sums
//           become the means. Grid: x = HQ, y = queries
//   s [HK][MANY][queries * G][DA] f32, ms [HK][MANY][queries * G]: their largest score and the
//   sum of the weights; st [queries][HQ]: the same of all pages so far, whose sums are in `o`.
// The sums go from page to page whatever `from` and `to` are, so they do not depend on where the
// pages are.
// With -DQ8 the queries are int8, their scales behind the next multiple of 16 of them.
// With -DTREE the call may be a tree (`tree.glsl`): a query then sees the keys of its own path in the order of their
// positions, so its bits are those it has where the path is the whole text. In step 0 a tile's rows have to be one
// query's then, as they are where G is a multiple of 16. For other G this step is two dispatches: that without
// -DTREE leaves out the KEYS keys that have rows of the call, by `past` = KEYS + n - 1 (else 0), and that with -DTREE
// -DONE has only these, for one query a workgroup. Its grid: x = HK 2, y = queries.
layout(constant_id = 0) const uint HK = 4;
// keys of a workgroup: 64 or 128; pages of a round at most, or a window's pieces of KEYS keys that a
// call may touch
layout(constant_id = 2) const uint KEYS = 128;
layout(constant_id = 3) const uint ROUND = 2;
const uint G = HQ / HK;
#include "pages.glsl"
// the queries of a call at most: a key head has rows for so many
layout(constant_id = 5) const uint FEW = 8;
#ifdef WINDOW
layout(constant_id = 4) const uint WIN = 2048;
// (those of one query, as many as the parts below take evenly)
const uint SEGS = (WIN / KEYS + 8u) / 8u * 8u, MANY = ROUND, LINES = FEW * G;
// the piece in which the window of position `p` begins
uint piece(uint p) { return (p + 1u > WIN ? p + 1u - WIN : 0u) / KEYS; }
#else
const uint SEGS = PG / KEYS, MANY = ROUND * SEGS, LINES = FEW * G;
#endif
// vec4 of a head
const uint DV = DA / 4u;
#ifdef TREE
#include "tree.glsl"
#endif
#if STEP == 0
#define SUMS F1
#else
#define SUMS V4
#endif
layout(push_constant) uniform Pc {
    H4 q; Tab tab; V4 o; SUMS s; V2 ms; V2 st; U1 pos; uint from; uint to; uint last; uint n;
#ifdef TREE
    Tree tree;
#else
    uint past;
#endif
};
// the position of the call's query `y`
uint place(uint y) {
#ifdef TREE
    return pos.v[0] + depth_of(tree, y);
#else
    return pos.v[0] + y;
#endif
}
#if STEP == 0
layout(local_size_x = 128) in;
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define IA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define IB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// tiles of keys: of the workgroup, of a subgroup; keys that a lane weighs for a query
const uint KT = KEYS / 16u, KS = KT / 4u, KL = KEYS / 8u;
// tiles of 16 columns: all, and a subgroup's of the values
const uint DT = DA / 16u, CT = DA / 64u;
// 16 queries, rows of DA; their scores [KEYS][16]; the weights times the values' scales [16][KEYS]
#ifdef TREE
// (all in one piece, one after the other: with three times the shared memory a call of 16 took 10 % longer, though
// this step alone did not; before them 32 rows of a path's keys as in a page, and then their values)
const uint AT_SCORE = 32u * DV;
const uint POOL = 64u * DV > AT_SCORE + KEYS * 16u ? 64u * DV : AT_SCORE + KEYS * 16u;
shared uint pool[POOL];
// where a tree's query finds its keys
shared uint row[32];
// where the row is that the query `y` of a tree sees at position `p`
uint row_at(uint y, uint p) {
    uint p0 = pos.v[0], d = p - p0;
    return p >= p0 && d <= tree.depth[y] ? p0 + tree.path[y * 32u + d] : p;
}
#else
shared f16vec4 qs[16u * DV];
shared float score[KEYS * 16u];
shared float16_t pv[16u * KEYS];
#endif

void main() {
    uint g = gl_WorkGroupID.x % HK, seg = gl_WorkGroupID.x / HK, i = LANE, sg = gl_SubgroupID;
    // of the queries' rows
    uint y0 = gl_WorkGroupID.y * 16u, rows = n * G;
#if defined(WINDOW)
    uint p0 = pos.v[0], first = (piece(p0) + seg) * KEYS;
#elif defined(ONE)
    uint p0 = pos.v[0], first = (p0 / KEYS + seg) * KEYS;
    seg = first / KEYS - from * SEGS;
    y0 = gl_WorkGroupID.y * G;
    rows = y0 + G;
#else
    uint first = from * PG + seg * KEYS, p0 = pos.v[0];
#endif
#ifdef TREE
    if (first >= p0 + n) { return; }
#else
    if (first + past >= p0 + n) { return; }
#endif
    uint64_t page = tab.v[first / PG];
    B1 k = B1(page), v = B1(page + VALS);
    F1 sk = F1(page + SCALES);
    uint r0 = g * PG + first % PG, to_s = (g * MANY + seg) * LINES;
    IA a[KS * DT];
    IB b[KT * CT];
    float by[KL], vs[KL];
#ifdef TREE
    // (not all of these keys are where their positions put them)
#ifdef ONE
    const bool mixed = true;
#else
    bool mixed = first + KEYS > p0 && is_tree(tree);
#endif
    if (mixed) {
        // (the call's rows are in two tiles of keys at most, the others are as in a text. First the rows: looked up for
        // every byte they would be waited for as often; the call is on one page)
        uint t0 = p0 > first ? (p0 - first) / 16u : 0u;
        if (i < 32u) { row[i] = g * PG + row_at(y0 / G, first + t0 * 16u + i) % PG; }
        barrier();
        [[unroll]] for (uint m = 0u; m < DV / 4u; m++) {
            uint e = i + m * 128u;
            pool[e] = U1(page).v[row[e / DV] * DV + e % DV];
        }
        [[unroll]] for (uint e = 0u; e < KL; e++) {
            uint c = i % 8u * KL + e, own = c - t0 * 16u;
            c = own < 32u ? row[own] : r0 + c;
            by[e] = sk.v[c];
            vs[e] = sk.v[ROWS + c];
        }
        barrier();
        [[unroll]] for (uint t = 0u; t < KS; t++) {
            uint own = sg * KS + t - t0;
            if (own < 2u) {
                [[unroll]] for (uint d = 0u; d < DT; d++) { coopMatLoad(a[t * DT + d], pool, own * 16u * DV + d * 4u, DV, RM); }
            } else {
                [[unroll]] for (uint d = 0u; d < DT; d++) { coopMatLoad(a[t * DT + d], k.v, (r0 + (sg * KS + t) * 16u) * DA + d * 16u, DA, RM); }
            }
        }
        barrier();
        [[unroll]] for (uint m = 0u; m < DV / 4u; m++) {
            uint e = i + m * 128u;
            i8vec4 x;
            [[unroll]] for (uint j = 0u; j < 4u; j++) { x[j] = v.v[value_at(row[e % 8u * 4u + j], e / 8u)]; }
            pool[e] = pack32(x);
        }
        barrier();
        [[unroll]] for (uint t = 0u; t < KT; t++) {
            uint own = t - t0;
            if (own < 2u) {
                [[unroll]] for (uint c = 0u; c < CT; c++) { coopMatLoad(b[t * CT + c], pool, (sg * DV + c * 16u) * 8u + own * 4u, 8u, CM); }
            } else {
                [[unroll]] for (uint c = 0u; c < CT; c++) { coopMatLoad(b[t * CT + c], v.v, values_at(r0 / 16u + t, sg * DV + c * 16u), 64u, CM); }
            }
        }
        barrier();
    } else
#endif
    {
        [[unroll]] for (uint t = 0u; t < KS; t++) {
            [[unroll]] for (uint d = 0u; d < DT; d++) {
                coopMatLoad(a[t * DT + d], k.v, (r0 + (sg * KS + t) * 16u) * DA + d * 16u, DA, RM);
            }
        }
        [[unroll]] for (uint t = 0u; t < KT; t++) {
            [[unroll]] for (uint c = 0u; c < CT; c++) {
                coopMatLoad(b[t * CT + c], v.v, values_at(r0 / 16u + t, sg * DV + c * 16u), 64u, CM);
            }
        }
        [[unroll]] for (uint e = 0u; e < KL; e++) {
            uint c = r0 + i % 8u * KL + e;
            by[e] = sk.v[c];
            vs[e] = sk.v[ROWS + c];
        }
    }
    uint w = i / 8u, k0 = i % 8u * KL;
    if (i < DV) {
        [[unroll]] for (uint j = 0u; j < 16u; j++) {
            uint e = y0 + j, at = e / G * HQ + g * G + e % G;
#ifdef Q8
            f16vec4 x = e < rows ? f16vec4(unpack8(int(U1(uvec2(q)).v[at * DV + i]))) : f16vec4(0.0);
#else
            f16vec4 x = e < rows ? q.v[at * DV + i] : f16vec4(0.0);
#endif
#ifdef TREE
            pool[(j * DV + i) * 2u] = packFloat2x16(x.xy);
            pool[(j * DV + i) * 2u + 1u] = packFloat2x16(x.zw);
#else
            qs[j * DV + i] = x;
#endif
        }
    }
#ifdef Q8
    uint at = (y0 + w) / G * HQ + g * G + (y0 + w) % G;
    float qf = y0 + w < rows ? F1(uvec2(q)).v[(n + 15u) / 16u * 16u * HQ * DV + at] : 0.0;
#endif
    barrier();
    ACC y[KS];
    [[unroll]] for (uint t = 0u; t < KS; t++) { y[t] = ACC(0.0); }
    [[unroll]] for (uint d = 0u; d < DT; d++) {
        BM c;
#ifdef TREE
        coopMatLoad(c, pool, d * 8u, 2u * DV, CM);
#else
        coopMatLoad(c, qs, d * 4u, DV, CM);
#endif
        [[unroll]] for (uint t = 0u; t < KS; t++) { y[t] = coopMatMulAdd(AM(a[t * DT + d]), c, y[t]); }
    }
    [[unroll]] for (uint t = 0u; t < KS; t++) {
#ifdef TREE
        coopMatStore(y[t], pool, AT_SCORE + (sg * KS + t) * 256u, 16u, RM);
#else
        coopMatStore(y[t], score, (sg * KS + t) * 256u, 16u, RM);
#endif
    }
    barrier();
    // eight lanes a query
    float x[KL], m = -1e30, sum = 0.0;
    [[unroll]] for (uint e = 0u; e < KL; e++) {
        uint own = place((y0 + w) / G);
        bool on = first + k0 + e <= own;
#ifdef WINDOW
        on = on && first + k0 + e + WIN > own;
#endif
#if defined(Q8)
        x[e] = on ? uintBitsToFloat(pool[AT_SCORE + (k0 + e) * 16u + w]) * (by[e] * qf) : -1e30;
#elif defined(TREE)
        x[e] = on ? uintBitsToFloat(pool[AT_SCORE + (k0 + e) * 16u + w]) * by[e] : -1e30;
#else
        x[e] = on ? score[(k0 + e) * 16u + w] * by[e] : -1e30;
#endif
        m = max(m, x[e]);
    }
    m = subgroupClusteredMax(m, 8u);
    float16_t zs[KL];
    [[unroll]] for (uint e = 0u; e < KL; e++) {
        precise float z = exp(x[e] - m);
        sum += z;
        zs[e] = float16_t(z * vs[e]);
    }
    [[unroll]] for (uint e = 0u; e < KL; e += 2u) {
#ifdef TREE
        pool[(w * KEYS + k0 + e) / 2u] = packFloat2x16(f16vec2(zs[e], zs[e + 1u]));
#else
        pv[w * KEYS + k0 + e] = zs[e];
        pv[w * KEYS + k0 + e + 1u] = zs[e + 1u];
#endif
    }
    sum = subgroupClusteredAdd(sum, 8u);
    if (k0 == 0u && y0 + w < rows) { ms.v[to_s + y0 + w] = vec2(m, sum); }
    barrier();
    ACC o[CT];
    [[unroll]] for (uint c = 0u; c < CT; c++) { o[c] = ACC(0.0); }
    [[unroll]] for (uint t = 0u; t < KT; t++) {
        AM z;
#ifdef TREE
        coopMatLoad(z, pool, t * 8u, KEYS / 2u, RM);
#else
        coopMatLoad(z, pv, t * 16u, KEYS, RM);
#endif
        [[unroll]] for (uint c = 0u; c < CT; c++) { o[c] = coopMatMulAdd(z, BM(b[t * CT + c]), o[c]); }
    }
#ifdef ONE
    // (the tile's last rows would be other queries')
    barrier();
    [[unroll]] for (uint c = 0u; c < CT; c++) { coopMatStore(o[c], pool, sg * DV + c * 16u, DA, RM); }
    barrier();
    for (uint e = i; e < G * DA; e += 128u) { s.v[(to_s + y0) * DA + e] = uintBitsToFloat(pool[e]); }
#else
    [[unroll]] for (uint c = 0u; c < CT; c++) {
        coopMatStore(o[c], s.v, (to_s + y0) * DA + sg * DV + c * 16u, DA, RM);
    }
#endif
}
#else
// A part of the workgroup, a quarter or an eighth, has the DA columns for as much of a page's segments.
layout(local_size_x = 256) in;
const uint PART = SEGS / (256u / DV);
shared float best[SEGS + 1u], size[SEGS + 1u];
shared vec4 part[256];
shared float top[8];

void main() {
    uint y = gl_WorkGroupID.y, h = gl_WorkGroupID.x, l = LANE, i = l % DV, p = place(y);
    uint to_o = (y * HQ + h) * DV + i, mine = h / G * MANY, line = y * G + h % G;
    vec2 all = vec2(-1e30, 0.0);
    vec4 a = vec4(0.0);
#ifdef WINDOW
    {
        // (a query's pieces are added up as its own position has them, not the call's)
        uint j0 = mine + piece(p) - piece(pos.v[0]), n = p / KEYS - piece(p) + 1u;
#else
    if (from > 0u) {
        all = st.v[y * HQ + h];
        a = o.v[to_o];
    }
    for (uint g = from; g < to && g * PG <= p; g++) {
        uint j0 = mine + (g - from) * SEGS, n = min((p - g * PG) / KEYS + 1u, SEGS);
#endif
        vec2 b = vec2(-1e30, 0.0);
        if (l < n) { b = ms.v[(j0 + l) * LINES + line]; }
        float m = subgroupMax(b.x);
        if (gl_SubgroupInvocationID == 0u) { top[gl_SubgroupID] = m; }
        // (loads of all segments first: each would be waited for)
        vec4 c[PART];
        [[unroll]] for (uint j = 0u; j < PART; j++) {
            uint e = l / DV * PART + j;
            c[j] = e < n ? s.v[((j0 + e) * LINES + line) * DV + i] : vec4(0.0);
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
        [[unroll]] for (uint j = 0u; j < PART; j++) { x = fma(c[j], vec4(best[l / DV * PART + j]), x); }
        part[l] = x;
        z = subgroupAdd(l < SEGS ? size[l] : 0.0);
        barrier();
        if (gl_SubgroupInvocationID == 0u) { top[gl_SubgroupID] = z; }
        x = part[i] + part[DV + i];
        x += part[2u * DV + i] + part[3u * DV + i];
#ifdef EIGHTHS
        x += part[4u * DV + i] + part[5u * DV + i];
        x += part[6u * DV + i] + part[7u * DV + i];
#endif
        a = fma(a, vec4(f), x);
        barrier();
        z = all.y * f;
        [[unroll]] for (uint j = 0u; j < 8u; j++) { z += top[j]; }
        all = vec2(m, z);
        barrier();
    }
#ifdef WINDOW
    if (l < DV) { o.v[to_o] = a / all.y; }
#else
    if (last == 0u && l == 0u) { st.v[y * HQ + h] = all; }
    if (l < DV) { o.v[to_o] = last == 0u ? a : a / all.y; }
#endif
}
#endif
