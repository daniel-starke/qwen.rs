#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// `pl_att.glsl`'s attention for one or a few queries, in two steps. A query's result does not
// depend on how many there are.
//   STEP 0  256 keys of one key head, for all queries and the HG query heads that read it, `RT` times
//           16 rows: the sums over these keys alone, of the pages `from` to `to`, so they are read once.
//           Grid: x = HK SEGS (to - from)
//   STEP 1  adds these to the sums of the pages before, for one query head. With `last` the sums
//           become the means. Grid: x = HQ, y = queries
//   s [HK][MANY][queries * HG][256] f32, ms [HK][MANY][queries * HG]: their largest score and the
//   sum of the weights; st [queries][HQ]: the same of all pages so far, whose sums are in `o`.
// The sums go from page to page whatever `from` and `to` are, so they do not depend on where the
// pages are.
layout(constant_id = 0) const uint HK = 4;
const uint G = HQ / HK;
#include "pages.glsl"
// rows of a key head: those of 8 queries
const uint SEGS = PG / 256u, MANY = 4u * SEGS, LINES = 8u * G;
#if STEP == 0
#define SUMS F1
#else
#define SUMS V4
#endif
layout(push_constant) uniform Pc {
    H1 q; Tab tab; V4 o; SUMS s; V2 ms; V2 st; U1 pos; F1 ix; uint from; uint to; uint last; uint n;
};
#if STEP == 0
layout(local_size_x = 256) in;
layout(constant_id = 1) const uint RT = 1;
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define IM coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// the queries, later the weights times the values' scales: rows of 256
shared float16_t aw[RT * 16u * 256u];
shared float red[8u * RT * 16u];

void main() {
    uint g = gl_WorkGroupID.x % HK, seg = gl_WorkGroupID.x / HK, i = LANE, sg = gl_SubgroupID, l = gl_SubgroupInvocationID;
    uint first = from * PG + seg * 256u, p0 = pos.v[0], rows = n * G;
    if (first >= p0 + n) { return; }
    uint64_t page = tab.v[first / PG];
    B1 k = B1(page), v = B1(page + VALS);
    F1 sk = F1(page + SCALES);
    uint r0 = g * PG + first % PG, mine = sg * 32u, to_s = (g * MANY + seg) * LINES;
    [[unroll]] for (uint r = 0u; r < RT * 16u; r++) {
        aw[r * 256u + i] = r < rows ? q.v[(r / G * HQ + g * G + r % G) * 256u + i] : float16_t(0.0);
    }
    uint own[8];
    ACC w;
    coopMatLoad(w, ix.v, 0u, 16u, RM);
    [[unroll]] for (uint e = 0u; e < 8u; e++) { own[e] = uint(w[e]); }
    barrier();

    // 32 keys a subgroup
    ACC a[RT * 2u];
    [[unroll]] for (uint j = 0u; j < RT * 2u; j++) { a[j] = ACC(0.0); }
    [[unroll]] for (uint d = 0u; d < 16u; d++) {
        IM b0, b1;
        coopMatLoad(b0, k.v, (r0 + mine) * 256u + d * 16u, 256u, CM);
        coopMatLoad(b1, k.v, (r0 + mine + 16u) * 256u + d * 16u, 256u, CM);
        BM h0 = BM(b0), h1 = BM(b1);
        [[unroll]] for (uint r = 0u; r < RT; r++) {
            AM c;
            coopMatLoad(c, aw, r * 4096u + d * 16u, 256u, RM);
            a[r * 2u] = coopMatMulAdd(c, h0, a[r * 2u]);
            a[r * 2u + 1u] = coopMatMulAdd(c, h1, a[r * 2u + 1u]);
        }
    }
    float by[16], vs[16];
    [[unroll]] for (uint e = 0u; e < 8u; e++) {
        [[unroll]] for (uint t = 0u; t < 2u; t++) {
            uint c = r0 + mine + t * 16u + own[e] % 16u;
            by[t * 8u + e] = sk.v[c];
            vs[t * 8u + e] = sk.v[ROWS + c];
        }
    }
    // the largest score of a row
    float m[RT * 16u];
    [[unroll]] for (uint r = 0u; r < RT; r++) {
        [[unroll]] for (uint t = 0u; t < 2u; t++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                bool on = first + mine + t * 16u + own[e] % 16u <= p0 + (r * 16u + own[e] / 16u) / G;
                a[r * 2u + t][e] = on ? a[r * 2u + t][e] * by[t * 8u + e] : -1e30;
            }
        }
        [[unroll]] for (uint c = 0u; c < 16u; c++) {
            float x = -1e30;
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                if (own[e] / 16u == c) { x = max(x, max(a[r * 2u][e], a[r * 2u + 1u][e])); }
            }
            m[r * 16u + c] = subgroupMax(x);
        }
    }
    barrier();
    if (l == 0u) { [[unroll]] for (uint r = 0u; r < RT * 16u; r++) { red[sg * RT * 16u + r] = m[r]; } }
    barrier();
    [[unroll]] for (uint r = 0u; r < RT * 16u; r++) {
        [[unroll]] for (uint j = 0u; j < 8u; j++) { m[r] = max(m[r], red[j * RT * 16u + r]); }
    }
    barrier();
    [[unroll]] for (uint r = 0u; r < RT; r++) {
        [[unroll]] for (uint e = 0u; e < 8u; e++) {
            // (the rows' largest, indexed by a lane's own elements)
            float x = m[r * 16u + own[e] / 16u];
            [[unroll]] for (uint t = 0u; t < 2u; t++) {
                a[r * 2u + t][e] = exp(a[r * 2u + t][e] - x);
            }
        }
        [[unroll]] for (uint c = 0u; c < 16u; c++) {
            float x = 0.0;
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                if (own[e] / 16u == c) { x += a[r * 2u][e] + a[r * 2u + 1u][e]; }
            }
            x = subgroupAdd(x);
            if (l == 0u) { red[(sg * RT + r) * 16u + c] = x; }
        }
        [[unroll]] for (uint t = 0u; t < 2u; t++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) { a[r * 2u + t][e] *= vs[t * 8u + e]; }
            coopMatStore(HAC(a[r * 2u + t]), aw, r * 4096u + mine + t * 16u, 256u, RM);
        }
    }
    barrier();
    if (i < rows) {
        float x = 0.0;
        [[unroll]] for (uint j = 0u; j < 8u; j++) { x += red[j * RT * 16u + i]; }
        ms.v[to_s + i] = vec2(m[i], x);
    }

    // 32 columns a subgroup
    ACC y[RT * 2u];
    [[unroll]] for (uint j = 0u; j < RT * 2u; j++) { y[j] = ACC(0.0); }
    [[unroll]] for (uint t = 0u; t < 16u; t++) {
        IM b0, b1;
        coopMatLoad(b0, v.v, (r0 + t * 16u) * 256u + mine, 256u, RM);
        coopMatLoad(b1, v.v, (r0 + t * 16u) * 256u + mine + 16u, 256u, RM);
        BM h0 = BM(b0), h1 = BM(b1);
        [[unroll]] for (uint r = 0u; r < RT; r++) {
            AM c;
            coopMatLoad(c, aw, r * 4096u + t * 16u, 256u, RM);
            y[r * 2u] = coopMatMulAdd(c, h0, y[r * 2u]);
            y[r * 2u + 1u] = coopMatMulAdd(c, h1, y[r * 2u + 1u]);
        }
    }
    [[unroll]] for (uint r = 0u; r < RT; r++) {
        [[unroll]] for (uint t = 0u; t < 2u; t++) {
            coopMatStore(y[r * 2u + t], s.v, (to_s + r * 16u) * 256u + mine + t * 16u, 256u, RM);
        }
    }
}
#else
layout(local_size_x = 64) in;
void main() {
    uint y = gl_WorkGroupID.y, h = gl_WorkGroupID.x, i = gl_LocalInvocationID.x, p = pos.v[0] + y;
    uint to_o = (y * HQ + h) * 64u + i, mine = h / G * MANY, line = y * G + h % G;
    vec2 all = vec2(-1e30, 0.0);
    vec4 a = vec4(0.0);
    if (from > 0u) {
        all = st.v[y * HQ + h];
        a = o.v[to_o];
    }
    for (uint g = from; g < to && g * PG <= p; g++) {
        uint j0 = (g - from) * SEGS, n = min((p - g * PG) / 256u + 1u, SEGS);
        vec2 b[SEGS];
        float m = all.x;
        for (uint j = 0u; j < n; j++) {
            b[j] = ms.v[(mine + j0 + j) * LINES + line];
            m = max(m, b[j].x);
        }
        precise float f = exp(all.x - m), z = all.y * f;
        precise vec4 c = a * f;
        for (uint j = 0u; j < n; j++) {
            f = exp(b[j].x - m);
            z = fma(b[j].y, f, z);
            c = fma(s.v[((mine + j0 + j) * LINES + line) * 64u + i], vec4(f), c);
        }
        all = vec2(m, z);
        a = c;
    }
    barrier();
    if (last == 0u && i == 0u) { st.v[y * HQ + h] = all; }
    o.v[to_o] = last == 0u ? a : a / all.y;
}
#endif
