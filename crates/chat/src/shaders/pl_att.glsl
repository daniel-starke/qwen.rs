#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// The attention of a piece's queries over all keys up to their own position (with -DFULL over all there
// are), HK heads of them,
// on `pl_heads.glsl`'s rows, over the pages `from` to `to`: `o` [n][HQ][256] f32. A call begins where
// the one for the pages before ended: `o` has the sums so far, `st` [n][HQ] the largest score and the
// sum of the weights. With `last` the sums become the means. A workgroup takes 16 queries of HT
// heads that read the same keys, so that these are loaded once for all of them, and
// goes through the keys once, GT tiles of 16 at a time: their scores, the largest one of each
// query so far, what that takes off the sums before, and the weighted values. Its four
// subgroups have a quarter of the 256 columns each: what a lane holds decides how many workgroups a
// core can have, and they wait for loads most of the time. They add up their scores through shared
// memory, where each finishes the tile with its number.
// Rows up to the next multiple of 16 are written. `ix` holds 0, 1, 2, ... and tells a lane which
// elements of a matrix it owns. `pos`: the first query's position, there are `n`.
// Grid: x = HQ / HT, y = positions / 16.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint HK = 4;
#include "pages.glsl"
layout(push_constant) uniform Pc { H1 q; Tab tab; F1 o; F1 ix; U1 pos; V2 st; uint n; uint from; uint to; uint last; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define IM coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

const uint HT = 2u, GT = 4u / HT;
// the subgroups' scores of the tiles
shared float part[4u * 4u * 256u];
// the tiles' scores, and their largest by row
shared float tot[4u * 256u];
shared float top[4u * 16u];
// the weights, and these times the values' scales
shared float16_t p[4u * 256u];
shared float16_t pv[4u * 256u];
shared float ks[GT * 16u], vs[GT * 16u];
// by row: the largest score so far, the sum of the weights, what the last step took off it
shared float best[HT * 16u], sum[HT * 16u], less[HT * 16u];

void main() {
    uint h = gl_WorkGroupID.x * HT, y0 = gl_WorkGroupID.y * 16u, sg = gl_SubgroupID, l = LANE;
    uint q0 = pos.v[0] + y0, nk = pos.v[0] + n, kh = h / (HQ / HK) * PG, c0 = sg * 64u;
    // row l: query l % 16 of head l / 16
    uint at = (y0 + l % 16u) * HQ + h + l / 16u;
    bool rows = l < HT * 16u, first = from == 0u;
    uint own[8];
    ACC t;
    coopMatLoad(t, ix.v, 0u, 16u, RM);
    [[unroll]] for (uint e = 0u; e < 8u; e++) { own[e] = uint(t[e]); }
    if (rows) {
        vec2 b = first ? vec2(-1e30, 0.0) : st.v[at];
        best[l] = b.x;
        sum[l] = b.y;
    }
    AM a[HT * 4u];
    ACC acc[HT * 4u];
    [[unroll]] for (uint j = 0u; j < HT; j++) {
        [[unroll]] for (uint d = 0u; d < 4u; d++) {
            uint b = (y0 * HQ + h + j) * 256u + c0 + d * 16u;
            coopMatLoad(a[j * 4u + d], q.v, b, HQ * 256u, RM);
            acc[j * 4u + d] = ACC(0.0);
            if (!first) { coopMatLoad(acc[j * 4u + d], o.v, b, HQ * 256u, RM); }
        }
    }
    // the tile that this subgroup finishes: of head `mj`, the `mg`th of the keys
    uint mj = sg / GT, mg = sg % GT;
#ifdef FULL
    uint end = min(nk, to * PG);
#else
    uint end = min(min(nk, q0 + 16u), to * PG);
#endif
    for (uint t0 = from * PG; t0 < end; t0 += 16u * GT) {
        uint64_t page = tab.v[t0 / PG];
        B1 k = B1(page), v = B1(page + VALS);
        uint r0 = kh + t0 % PG;
        if (l < 16u * GT) {
            F1 s = F1(page + SCALES);
            ks[l] = s.v[r0 + l];
            vs[l] = s.v[ROWS + r0 + l];
        }
        [[unroll]] for (uint g = 0u; g < GT; g++) {
            ACC s[HT];
            [[unroll]] for (uint j = 0u; j < HT; j++) { s[j] = ACC(0.0); }
            if (t0 + g * 16u < end) {
                [[unroll]] for (uint d = 0u; d < 4u; d++) {
                    IM b;
                    coopMatLoad(b, k.v, (r0 + g * 16u) * 256u + c0 + d * 16u, 256u, CM);
                    BM c = BM(b);
                    [[unroll]] for (uint j = 0u; j < HT; j++) {
                        s[j] = coopMatMulAdd(a[j * 4u + d], c, s[j]);
                    }
                }
            }
            [[unroll]] for (uint j = 0u; j < HT; j++) { coopMatStore(s[j], part, ((j * GT + g) * 4u + sg) * 256u, 16u, RM); }
        }
        barrier();
        t = ACC(0.0);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            ACC z;
            coopMatLoad(z, part, (sg * 4u + i) * 256u, 16u, RM);
            t = t + z;
        }
        [[unroll]] for (uint e = 0u; e < 8u; e++) {
#ifdef FULL
            bool on = t0 + mg * 16u + own[e] % 16u < nk;
#else
            // keys behind a query's own position
            bool on = t0 + mg * 16u + own[e] % 16u <= q0 + own[e] / 16u;
#endif
            t[e] = on ? t[e] * ks[mg * 16u + own[e] % 16u] : -1e30;
        }
        coopMatStore(t, tot, sg * 256u, 16u, RM);
        barrier();
        if (l < 64u) {
            float r = tot[l * 16u];
            [[unroll]] for (uint e = 1u; e < 16u; e++) { r = max(r, tot[l * 16u + e]); }
            top[l] = r;
        }
        barrier();
        if (rows) {
            float r = best[l];
            [[unroll]] for (uint g = 0u; g < GT; g++) { r = max(r, top[(l / 16u * GT + g) * 16u + l % 16u]); }
            less[l] = exp(best[l] - r);
            best[l] = r;
        }
        barrier();
        // stride 0: every column is the 16 rows' value
        ACC m;
        coopMatLoad(m, best, mj * 16u, 0u, CM);
        [[unroll]] for (uint e = 0u; e < 8u; e++) { t[e] = exp(t[e] - m[e]); }
        coopMatStore(HAC(t), p, sg * 256u, 16u, RM);
        [[unroll]] for (uint e = 0u; e < 8u; e++) { t[e] *= vs[mg * 16u + own[e] % 16u]; }
        coopMatStore(HAC(t), pv, sg * 256u, 16u, RM);
        [[unroll]] for (uint j = 0u; j < HT; j++) {
            coopMatLoad(m, less, j * 16u, 0u, CM);
            [[unroll]] for (uint d = 0u; d < 4u; d++) { acc[j * 4u + d] = acc[j * 4u + d] * m; }
        }
        barrier();
        if (rows) {
            float r = sum[l] * less[l];
            [[unroll]] for (uint g = 0u; g < GT; g++) {
                [[unroll]] for (uint e = 0u; e < 16u; e++) { r += float(p[((l / 16u * GT + g) * 16u + l % 16u) * 16u + e]); }
            }
            sum[l] = r;
        }
        [[unroll]] for (uint g = 0u; g < GT; g++) {
            if (t0 + g * 16u < end) {
                AM w[HT];
                [[unroll]] for (uint j = 0u; j < HT; j++) { coopMatLoad(w[j], pv, (j * GT + g) * 256u, 16u, RM); }
                [[unroll]] for (uint d = 0u; d < 4u; d++) {
                    IM b;
                    coopMatLoad(b, v.v, values_at(r0 / 16u + g, c0 + d * 16u), 64u, CM);
                    BM c = BM(b);
                    [[unroll]] for (uint j = 0u; j < HT; j++) {
                        acc[j * 4u + d] = coopMatMulAdd(w[j], c, acc[j * 4u + d]);
                    }
                }
            }
        }
        barrier();
    }
    barrier();
    if (rows) {
        if (last == 0u) { st.v[at] = vec2(best[l], sum[l]); }
        less[l] = last == 0u ? 1.0 : 1.0 / sum[l];
    }
    barrier();
    [[unroll]] for (uint j = 0u; j < HT; j++) {
        coopMatLoad(t, less, j * 16u, 0u, CM);
        [[unroll]] for (uint d = 0u; d < 4u; d++) {
            coopMatStore(acc[j * 4u + d] * t, o.v, (y0 * HQ + h + j) * 256u + c0 + d * 16u, HQ * 256u, RM);
        }
    }
}
