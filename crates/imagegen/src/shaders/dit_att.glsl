#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// The transformer's attention on the rows of `dit_qkv.glsl`: queries `q`
// [32][qs][128] (rows `qoff` on) against two ranges of keys, `k0` / `v0`
// [32 / G][s0][128] (the first `n0` rows) and `k1` / `v1` [32][s1][128] (the first
// `n1`), to `o` [qs][A] f16. With I8 queries and keys are int8, a scale a row behind them.
// Heads of HD channels instead of 128 are for f16 rows. With SEEN only the first `seen`[i] rows of
// the 16 from row 16 i of the second range on are there, for GK = 1.
// With `causal`, query row r sees the keys of the
// first range up to row r only (the prompt's rows; queries and keys of one pass).
// A subgroup takes 16 BQ queries of one head and goes through the keys once, 16 GK at a time:
// their scores, the largest one of each query so far, what that takes off the sums before,
// and the weighted values. All of it stays in registers: the four lanes 4j .. 4j + 3 hold rows
// j and j + 8 of a 16 x 16 matrix. A step's weighted values are summed in f16, twice as fast
// as in f32, and the steps in f32; the scores in f32, since the exponential multiplies
// their error, or of int8 rows four times as fast and exact in int32.
// The workgroup's subgroups share the keys and values, which go through shared memory a step
// ahead. There a tile of 16 rows x 16 channels lies in one piece: the 32 lanes' parts of a
// tile are then in different banks (rows 256 bytes apart are all in one, and a load takes 8x
// as long).
// Of the `nq` queries' rows of `o` those up to the next multiple of 16 are written too.
// Grid: x = queries / (16 BQ subgroups), y = heads.
layout(local_size_x_id = 3) in;
layout(constant_id = 0) const uint BQ = 1;
// heads of the queries that share a head of the keys
layout(constant_id = 1) const uint G = 1;
// width of a row of `o`
layout(constant_id = 2) const uint A = 4096;
// invocations
layout(constant_id = 3) const uint NL = 128;
layout(constant_id = 4) const uint GK = 1;
// (16 bytes i of rows of values: the row, the place in it)
#ifdef HD
#define ROW(i) ((i) / VB)
#define AT(i) ((i) % VB)
#else
#define HD 128u
#define ROW(i) ((i) >> 4u)
#define AT(i) ((i) & 15u)
#endif
#ifdef I8
#define Q B1
#else
#define Q H1
#endif
layout(push_constant) uniform Pc { Q q; U4 k0; U4 v0; U4 k1; U4 v1; H1 o; uint qs; uint qoff; uint s0; uint n0; uint s1; uint n1; uint causal; uint nq;
#ifdef SEEN
    U1 seen;
#endif
};

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// a tile of the queries and of the keys, its channels, the tiles of a row, a score's sum
#ifdef I8
#define QM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define KM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>
#define SM coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ZERO 0
const uint KC = 32u, KT = 4u;
#else
#define QM AM
#define KM BM
#define SM ACC
#define ZERO 0.0
const uint KC = 16u, KT = HD / 16u;
#endif
// tiles and 16 bytes of a row of the values
const uint VT = HD / 16u, VB = HD / 8u;

// keys of a step; 16 bytes of its keys and of all, those a lane loads; from one tile to the
// next (with a gap, for the stores' banks), of 16 keys and their values, of a step
const uint KB = 16u * GK, NK = KB * 2u * KT, NE = NK + KB * VB, ML = NE / NL, TS = 34u, KS = (KT + VT) * TS, NS = GK * KS;
shared uvec4 kv[2u * NS];
#ifdef I8
// the scales of the two steps' keys
shared float kscale[2u * KB];
#endif
// where 16 bytes i of keys [KB][2 KT], then values [KB][VB] go
uint place(uint i) {
    bool v = i >= NK;
    i = v ? i - NK : i;
    uint row = v ? ROW(i) : i / (2u * KT), c = v ? AT(i) : i % (2u * KT);
    return (row >> 4u) * KS + ((v ? KT : 0u) + (c >> 1u)) * TS + (row & 15u) * 2u + (c & 1u);
}
// of the elements 0-7 of a matrix that a lane holds: which of its two rows, the column
#define HALF(e) ((e) >> 2u)
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))

uint h, steps0, nn0;

// the row of key `i` of step `s`
uint key(uint s, uint i) {
    bool one = s < steps0;
    uint t = (one ? s : s - steps0) * KB + i;
    // (a range's last step reads its last key again instead of what is behind it)
    return h / G * (one ? s0 : s1) + min(t, (one ? nn0 : n1) - 1u);
}

uvec4 part(uint s, uint i) {
    if (i < NK) {
        uint at = key(s, i / (2u * KT)) * 2u * KT + i % (2u * KT);
        return s < steps0 ? k0.v[at] : k1.v[at];
    }
    i -= NK;
    uint at = key(s, ROW(i)) * VB + AT(i);
    return s < steps0 ? v0.v[at] : v1.v[at];
}

#ifdef I8
float scale(uint s, uint i) {
    uint rows = gl_NumWorkGroups.y / G * 32u;
    return s < steps0 ? F1(uvec2(k0)).v[rows * s0 + key(s, i)] : F1(uvec2(k1)).v[rows * s1 + key(s, i)];
}
#endif

void main() {
    uint l = LANE, all = NL / 32u * 16u * BQ;
    h = gl_WorkGroupID.y;
    uint w0 = qoff + gl_WorkGroupID.x * all, q0 = w0 + gl_SubgroupID * 16u * BQ;
    // (no query of the workgroup sees a later key)
    nn0 = causal != 0u ? min(n0, w0 + all) : n0;
    steps0 = (nn0 + KB - 1u) / KB;
    uint steps = steps0 + (n1 + KB - 1u) / KB;
    // a workgroup's last queries may not be there: it computes the last ones there are instead
    uint qe = qoff + ((nq + 15u) & ~15u);
    QM a[BQ * KT];
    ACC acc[BQ * VT];
    // of the lane's two rows of a tile: the largest score, the sum of the weights
    vec2 top[BQ], sum[BQ];
#ifdef I8
    // of the lane's two rows: the queries' scales
    vec2 qscale[BQ];
#endif
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        top[i] = vec2(-1e30);
        sum[i] = vec2(0.0);
        uint row = h * qs + min(q0 + i * 16u, qe - 16u);
        [[unroll]] for (uint d = 0u; d < KT; d++) { coopMatLoad(a[i * KT + d], q.v, row * HD + d * KC, HD, RM); }
        [[unroll]] for (uint d = 0u; d < VT; d++) { acc[i * VT + d] = ACC(0.0); }
#ifdef I8
        F1 qf = F1(uvec2(q));
        row += gl_NumWorkGroups.y * qs * 32u + (gl_SubgroupInvocationID >> 2u);
        qscale[i] = vec2(qf.v[row], qf.v[row + 8u]);
#endif
    }
    [[unroll]] for (uint m = 0u; m < ML; m++) { kv[place(l + m * NL)] = part(0u, l + m * NL); }
#ifdef I8
    if (l < KB) { kscale[l] = scale(0u, l); }
#endif
#ifdef SEEN
    uint there = seen.v[0];
#endif
    barrier();
    [[dont_unroll]] for (uint s = 0u; s < steps; s++) {
        uint now = (s & 1u) * NS, next = NS - now, sn = min(s + 1u, steps - 1u);
        uvec4 ahead[ML];
        [[unroll]] for (uint m = 0u; m < ML; m++) { ahead[m] = part(sn, l + m * NL); }
#ifdef I8
        float ahead_scale = l < KB ? scale(sn, l) : 0.0;
#endif
#ifdef SEEN
        uint ahead_there = seen.v[sn - min(sn, steps0)];
#endif
        ACC sc[BQ * GK];
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            SM si[BQ];
            [[unroll]] for (uint i = 0u; i < BQ; i++) { si[i] = SM(ZERO); }
            [[unroll]] for (uint d = 0u; d < KT; d++) {
                KM b;
                coopMatLoad(b, kv, now + g * KS + d * TS, 2u, CM);
                [[unroll]] for (uint i = 0u; i < BQ; i++) { si[i] = coopMatMulAdd(a[i * KT + d], b, si[i]); }
            }
#ifdef I8
            vec4 kf;
            [[unroll]] for (uint e = 0u; e < 4u; e++) { kf[e] = kscale[(s & 1u) * KB + g * 16u + COL(e)]; }
#endif
            [[unroll]] for (uint i = 0u; i < BQ; i++) {
#ifdef I8
                [[unroll]] for (uint e = 0u; e < 8u; e++) { sc[i * GK + g][e] = float(si[i][e]) * (qscale[i][HALF(e)] * kf[e & 3u]); }
#else
                sc[i * GK + g] = si[i];
#endif
            }
        }
        // keys past the range, and with `causal` past the query
        bool one = s < steps0, cz = causal != 0u && one;
        uint t = (one ? s : s - steps0) * KB, nk = one ? nn0 : n1;
        if (t + KB > nk || (cz && t + KB > q0 + 1u)) {
            [[unroll]] for (uint i = 0u; i < BQ * GK; i++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                    uint kn = t + i % GK * 16u + COL(e);
                    uint row = q0 + i / GK * 16u + (gl_SubgroupInvocationID >> 2u) + 8u * HALF(e);
                    if (kn >= nk || (cz && kn > row)) { sc[i][e] = -1e30; }
                }
            }
        }
#ifdef SEEN
        if (there < 16u) {
            [[unroll]] for (uint i = 0u; i < BQ; i++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) { if (COL(e) >= there) { sc[i][e] = -1e30; } }
            }
        }
        there = ahead_there;
#endif
        AM w[BQ * GK];
        // (rescaled always: a branch around it copies all sums)
        vec2 less[BQ];
        [[unroll]] for (uint i = 0u; i < BQ; i++) {
            vec2 r = top[i];
            [[unroll]] for (uint g = 0u; g < GK; g++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) { r[HALF(e)] = max(r[HALF(e)], sc[i * GK + g][e]); }
            }
            r = subgroupClusteredMax(r, 4u);
            less[i] = exp(top[i] - r);
            sum[i] *= less[i];
            top[i] = r;
            [[unroll]] for (uint g = 0u; g < GK; g++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                    float16_t p = float16_t(exp(sc[i * GK + g][e] - r[HALF(e)]));
                    w[i * GK + g][e] = p;
                    sum[i][HALF(e)] += float(p);
                }
            }
        }
        [[unroll]] for (uint d = 0u; d < VT; d++) {
            HAC c[BQ];
            [[unroll]] for (uint g = 0u; g < GK; g++) {
                BM b;
                coopMatLoad(b, kv, now + g * KS + (KT + d) * TS, 2u, RM);
                [[unroll]] for (uint i = 0u; i < BQ; i++) { c[i] = coopMatMulAdd(w[i * GK + g], b, g == 0u ? HAC(0.0) : c[i]); }
            }
            [[unroll]] for (uint i = 0u; i < BQ; i++) {
                const uint j = i * VT + d;
                [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[j][e] = fma(acc[j][e], less[i][HALF(e)], float(c[i][e])); }
            }
        }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < ML; m++) { kv[next + place(l + m * NL)] = ahead[m]; }
#ifdef I8
        if (l < KB) { kscale[(~s & 1u) * KB + l] = ahead_scale; }
#endif
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        vec2 f = 1.0 / subgroupClusteredAdd(sum[i], 4u);
        [[unroll]] for (uint d = 0u; d < VT; d++) {
            HAC r;
            [[unroll]] for (uint e = 0u; e < 8u; e++) { r[e] = float16_t(acc[i * VT + d][e] * f[HALF(e)]); }
            if (q0 + i * 16u < qe) { coopMatStore(r, o.v, (q0 + i * 16u) * A + h * HD + d * 16u, A, RM); }
        }
    }
}
