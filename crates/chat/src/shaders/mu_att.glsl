#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// The attention of a piece's queries, int8 (`pl_heads.glsl` with -DQ8, `mu_heads.glsl`), over all keys up to their
// own position (with -DWINDOW over the last WIN of them, whatever `from` and `to` say) of the pages `from` to `to`: `o` [n][HQ][DA] f32. A call begins where the
// one for the pages before ended: `o` has the sums so far, `st` [n][HQ] the largest score and the sum of the
// weights. With `last` the sums become the means.
// A subgroup takes 16 queries of one head and goes through the keys once, KB at a time: their scores, exact in
// int32, the largest one of each query so far, what that takes off the sums before, and the weighted values. For
// these the weights of a step, times the values' scales, are 8 bits of the step's largest one of the query, so
// the values stay int8 and their sums over a step are exact; those over the steps are f32. All of it stays in
// registers: the four lanes 4j .. 4j + 3 hold the rows j and j + 8 of a 16 x 16 matrix.
// The workgroup's subgroups share the keys and values, which go through shared memory a step ahead, every tile in one
// piece: they are four heads, or, of heads of 256, of which 4 or 6 have the same keys, two and two tiles of queries.
// Rows up to the next multiple of 16 are written. `pos`: the first query's position, there are `n`.
// Grid: x = HQ / HT, y = positions / (16 QT).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint HK = 2;
#ifdef WINDOW
layout(constant_id = 1) const uint WIN = 2048;
#endif
#include "pages.glsl"
// heads and tiles of queries of a workgroup
const uint HT = DA == 256u ? 2u : 4u, QT = 4u / HT;
layout(push_constant) uniform Pc { B1 q; Tab tab; F1 o; U1 pos; V2 st; uint n; uint from; uint to; uint last; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define SM coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define QM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define WM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define KM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>

// 16 keys of a step and 32 of their values (twice as many do not fit the registers); the tiles of 32 dimensions
// of 16 keys, and of 16 of 32 values
const uint GK = 512u / DA, GV = GK / 2u, KB = 16u * GK, KT = DA / 32u, VT = DA / 16u;
// 16 bytes from one tile to the next (with a gap, for the stores' banks), of a step; the first of its values
const uint TS = 34u, VALUES = GK * KT * TS, NS = VALUES + GV * VT * TS;
shared uvec4 kv[2u * NS];
// the scales of the keys and of the values
shared vec2 scale[2u * KB];

// The score of a key that a query does not see. A window's first keys may be none of a query's: this is
// less than the largest score at the start, so that they weigh nothing then too.
#ifdef WINDOW
#define NONE -2e30
#else
#define NONE -1e30
#endif
// of the elements 0-7 of a matrix that a lane holds: which of its two rows, the column
#define HALF(e) ((e) >> 2u)
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))

// 16 bytes of a key; a lane's part of a step's keys, and of their values, 16 keys of each of so many dimensions
const uint KW = DA / 16u, ML = GK * DA / 128u;
uvec4 k2[ML], v2[ML];
vec2 s2;
void fetch(uint kh, uint t) {
    uint l = LANE, r = kh * PG + t % PG;
    uint64_t page = tab.v[t / PG];
    U4 k = U4(page), v = U4(page + VALS);
    [[unroll]] for (uint m = 0u; m < ML; m++) {
        uint i = l + m * 128u;
        k2[m] = k.v[r * KW + i];
        v2[m] = v.v[values_at(r / 16u + i / DA, i % DA) / 16u];
    }
    F1 s = F1(page + SCALES);
    uint m = r + min(l, KB - 1u);
    s2 = vec2(s.v[m], s.v[ROWS + m]);
}
// 16 keys' bytes as a tile has them: 2 q, 2 q + 1, 2 q + 8 and 2 q + 9 side by side. Then a lane's elements of
// the weights' matrix belong to the keys whose scores it has.
uvec4 ordered(uvec4 v) {
    return uvec4(v.xx >> uvec2(0u, 16u) & 0xFFFFu | v.zz >> uvec2(0u, 16u) << 16u, v.yy >> uvec2(0u, 16u) & 0xFFFFu | v.ww >> uvec2(0u, 16u) << 16u);
}
// to the half b of shared memory
void stage(uint b) {
    uint l = LANE;
    [[unroll]] for (uint m = 0u; m < ML; m++) {
        uint i = l + m * 128u, r = i / KW, g = i / DA, d = i % DA;
        kv[b * NS + (r / 16u * KT + i % KW / 2u) * TS + r % 16u * 2u + (i & 1u)] = k2[m];
        kv[b * NS + VALUES + (g / 2u * VT + d / 16u) * TS + d % 16u * 2u + g % 2u] = ordered(v2[m]);
    }
    if (l < KB) { scale[b * KB + l] = s2; }
}

void main() {
    uint h = gl_WorkGroupID.x * HT + gl_SubgroupID % HT, y0 = (gl_WorkGroupID.y * QT + gl_SubgroupID / HT) * 16u, kh = h / (HQ / HK);
    uint q0 = pos.v[0] + y0, me = gl_SubgroupInvocationID;
    uint end = min(min(pos.v[0] + n, pos.v[0] + (gl_WorkGroupID.y + 1u) * QT * 16u), to * PG);
#ifdef WINDOW
    uint t = (q0 + 1u - min(q0 + 1u, WIN)) / KB * KB;
#else
    uint t = from * PG;
#endif
    bool first = from == 0u;
    // of the lane's two rows: the queries' scales, the largest score, its part of the sum of the weights
    uvec2 row = (y0 + uvec2(me >> 2u, (me >> 2u) + 8u)) * HQ + h;
    F1 qs = F1(uint64_t(q) + uint64_t((n + 15u) / 16u * 16u * HQ * DA));
    // (the scores are powers of 2)
    vec2 qf = vec2(qs.v[row.x], qs.v[row.y]) * 1.44269504, top = vec2(-1e30), sum = vec2(0.0);
    if (!first) {
        vec2 a = st.v[row.x], b = st.v[row.y];
        top = vec2(a.x, b.x);
        if ((me & 3u) == 0u) { sum = vec2(a.y, b.y); }
    }
    QM a[KT];
    [[unroll]] for (uint d = 0u; d < KT; d++) { coopMatLoad(a[d], q.v, (y0 * HQ + h) * DA + d * 32u, HQ * DA, RM); }
    ACC acc[VT];
    [[unroll]] for (uint d = 0u; d < VT; d++) {
        acc[d] = ACC(0.0);
        if (!first) { coopMatLoad(acc[d], o.v, (y0 * HQ + h) * DA + d * 16u, HQ * DA, RM); }
    }
    fetch(kh, t);
    stage(0u);
    barrier();
    // (unrolled the loop has not enough registers)
    [[dont_unroll]]
    for (uint b = 0u; t < end; t += KB) {
        // (at the end its own once more: behind a condition the driver would hand the loaded words on by copies, which
        // wait for them)
        fetch(kh, t + KB < end ? t + KB : t);
        ACC sc[GK];
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            SM s = SM(0);
            [[unroll]] for (uint d = 0u; d < KT; d++) {
                KM c;
                coopMatLoad(c, kv, b * NS + (g * KT + d) * TS, 2u, CM);
                s = coopMatMulAdd(a[d], c, s);
            }
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                sc[g][e] = float(s[e]) * (qf[HALF(e)] * scale[b * KB + g * 16u + COL(e)].x);
            }
        }
        bool hides = t + KB > q0 + 1u;
#ifdef WINDOW
        hides = hides || t + WIN < q0 + 16u;
#endif
        if (hides) {
            [[unroll]] for (uint g = 0u; g < GK; g++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                    uint kn = t + g * 16u + COL(e), at = q0 + (me >> 2u) + 8u * HALF(e);
                    bool on = kn <= at;
#ifdef WINDOW
                    on = on && kn + WIN > at;
#endif
                    if (!on) { sc[g][e] = NONE; }
                }
            }
        }
        vec2 r = top;
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) { r[HALF(e)] = max(r[HALF(e)], sc[g][e]); }
        }
        r = subgroupClusteredMax(r, 4u);
        vec2 less = exp2(top - r), big = vec2(0.0);
        sum *= less;
        top = r;
        // the weights times the values' scales, and the largest of them
        float p[GK * 8u];
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float x = exp2(sc[g][e] - r[HALF(e)]);
                sum[HALF(e)] += x;
                x *= scale[b * KB + g * 16u + COL(e)].y;
                p[g * 8u + e] = x;
                big[HALF(e)] = max(big[HALF(e)], x);
            }
        }
        big = max(subgroupClusteredMax(big, 4u), vec2(1e-30));
        vec2 to = 255.0 / big, back = big / 255.0;
        WM w[GV];
        [[unroll]] for (uint z = 0u; z < GV; z++) {
            [[unroll]] for (uint e = 0u; e < 16u; e++) {
                w[z][e] = uint8_t(roundEven(p[(z * 2u + (e >> 2u & 1u)) * 8u + (e >> 3u) * 4u + (e & 3u)] * to[e >> 3u]));
            }
        }
        [[unroll]] for (uint d = 0u; d < VT; d++) {
            SM c = SM(0);
            [[unroll]] for (uint z = 0u; z < GV; z++) {
                KM v;
                coopMatLoad(v, kv, b * NS + VALUES + (z * VT + d) * TS, 2u, CM);
                c = coopMatMulAdd(w[z], v, c);
            }
            [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[d][e] = fma(acc[d][e], less[HALF(e)], float(c[e]) * back[HALF(e)]); }
        }
#ifndef WINDOW
        // (the lanes' parts become one where a page ends, as they do where a call for some of the pages ends)
        if ((t + KB) % PG == 0u) {
            sum = subgroupClusteredAdd(sum, 4u);
            if ((me & 3u) != 0u) { sum = vec2(0.0); }
        }
#endif
        // (nobody reads that half before the barrier)
        b = 1u - b;
        stage(b);
        barrier();
    }
    sum = subgroupClusteredAdd(sum, 4u);
    // (a workgroup's last positions may be none)
    if (QT > 1u && y0 >= (n + 15u) / 16u * 16u) { return; }
    vec2 f = vec2(1.0);
    if (last == 0u) {
        if ((me & 3u) == 0u) {
            st.v[row.x] = vec2(top.x, sum.x);
            st.v[row.y] = vec2(top.y, sum.y);
        }
    } else {
        f = 1.0 / sum;
    }
    [[unroll]] for (uint d = 0u; d < VT; d++) {
        [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[d][e] *= f[HALF(e)]; }
        coopMatStore(acc[d], o.v, (y0 * HQ + h) * DA + d * 16u, HQ * DA, RM);
    }
}
