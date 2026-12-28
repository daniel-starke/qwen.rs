#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// The encoder's attention over a whole piece of `n` rows (`split.glsl`): queries `q` [8][all][160] int8 with scales
// `qs` [8][all] over keys `k`, `ks` of the same form and values `v` [8][all][160] f16, to `o` [n][1280] f16.
// A subgroup takes 16 queries of one head and goes through the keys once, 32 at a time: their scores, exact in int32,
// the largest one of each query so far, what that takes off the sums before, and the weighted values. All of it
// stays in registers: the four lanes 4j .. 4j + 3 hold rows j and j + 8 of a 16 x 16 matrix. A step's weighted values
// are summed in f16, twice as fast as in f32, and the steps in f32.
// The workgroup's subgroups share the keys and values, which go through shared memory a step ahead. There a tile of 16
// rows x 32 bytes lies in one piece: the 32 lanes' parts of a tile are then in different banks.
// Rows of `o` up to the next multiple of 16 are written.
// Grid: x = n / 64, y = heads.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { U4 q; F1 qs; U4 k; F1 ks; U4 v; H1 o; uint all; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define QM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define KM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>
#define WM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define VM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// tiles of a row of keys and of values, 16 bytes of both; keys of a step, in blocks of 16
const uint KT = 5u, VT = 10u, KW = 10u, VW = 20u, GK = 2u, KB = 16u * GK;
// 16 bytes of a step's keys and of all, those that a lane loads; from one tile to the next (with a gap, for the stores'
// banks), of 16 keys and their values, of a step
const uint NK = KB * KW, NE = NK + KB * VW, ML = (NE + 127u) / 128u, TS = 34u, KS = (KT + VT) * TS, NS = GK * KS;
shared uvec4 kv[2u * NS];
// the scales of the two steps' keys
shared float kscale[2u * KB];

// where 16 bytes i of keys [KB][KW], then values [KB][VW] go
uint place(uint i) {
    bool val = i >= NK;
    i -= val ? NK : 0u;
    uint row = i / (val ? VW : KW), c = i % (val ? VW : KW);
    return (row >> 4u) * KS + ((val ? KT : 0u) + (c >> 1u)) * TS + (row & 15u) * 2u + (c & 1u);
}
// of the elements 0-7 of a matrix that a lane holds: which of its two rows, the column
#define HALF(e) ((e) >> 2u)
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))

// the row of key `i` of step `s` (the last step reads the last key again instead of what is behind it)
uint key(uint s, uint i) { return gl_WorkGroupID.y * all + min(s * KB + i, n - 1u); }

uvec4 part(uint s, uint i) {
    if (i < NK) { return k.v[key(s, i / KW) * KW + i % KW]; }
    i -= NK;
    return v.v[key(s, i / VW) * VW + i % VW];
}

void main() {
    uint l = LANE, h = gl_WorkGroupID.y, steps = (n + KB - 1u) / KB, end = (n + 15u) & ~15u;
    uint q0 = (gl_WorkGroupID.x * 4u + gl_SubgroupID) * 16u;
    // (a workgroup's last queries may not be there: it computes the last ones there are instead)
    uint row = h * all + min(q0, end - 16u), mine = row + (gl_SubgroupInvocationID >> 2u);
    QM a[KT];
    [[unroll]] for (uint d = 0u; d < KT; d++) { coopMatLoad(a[d], q.v, row * 10u + d * 2u, 10u, RM); }
    ACC acc[VT];
    [[unroll]] for (uint d = 0u; d < VT; d++) { acc[d] = ACC(0.0); }
    // of the lane's two rows of a tile: the queries' scales, the largest score, the sum of the weights
    vec2 qf = vec2(qs.v[mine], qs.v[mine + 8u]), top = vec2(-1e30), sum = vec2(0.0);
    [[unroll]] for (uint m = 0u; m < ML; m++) {
        const uint i = l + m * 128u;
        if (i < NE) { kv[place(i)] = part(0u, i); }
    }
    if (l < KB) { kscale[l] = ks.v[key(0u, l)]; }
    barrier();
    [[dont_unroll]] for (uint s = 0u; s < steps; s++) {
        uint now = (s & 1u) * NS, next = NS - now, sn = min(s + 1u, steps - 1u);
        uvec4 ahead[ML];
        [[unroll]] for (uint m = 0u; m < ML; m++) { if (l + m * 128u < NE) { ahead[m] = part(sn, l + m * 128u); } }
        float ahead_scale = l < KB ? ks.v[key(sn, l)] : 0.0;
        ACC sc[GK];
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            IAC si = IAC(0);
            [[unroll]] for (uint d = 0u; d < KT; d++) {
                KM b;
                coopMatLoad(b, kv, now + g * KS + d * TS, 2u, CM);
                si = coopMatMulAdd(a[d], b, si);
            }
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const uint c = g * 16u + COL(e);
                sc[g][e] = s * KB + c < n ? float(si[e]) * (qf[HALF(e)] * kscale[(s & 1u) * KB + c]) : -1e30;
            }
        }
        vec2 r = top;
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) { r[HALF(e)] = max(r[HALF(e)], sc[g][e]); }
        }
        r = subgroupClusteredMax(r, 4u);
        vec2 less = exp(top - r);
        sum *= less;
        top = r;
        WM w[GK];
        [[unroll]] for (uint g = 0u; g < GK; g++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float16_t p = float16_t(exp(sc[g][e] - r[HALF(e)]));
                w[g][e] = p;
                sum[HALF(e)] += float(p);
            }
        }
        [[unroll]] for (uint d = 0u; d < VT; d++) {
            HAC c = HAC(0.0);
            [[unroll]] for (uint g = 0u; g < GK; g++) {
                VM b;
                coopMatLoad(b, kv, now + g * KS + (KT + d) * TS, 2u, RM);
                c = coopMatMulAdd(w[g], b, c);
            }
            [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[d][e] = fma(acc[d][e], less[HALF(e)], float(c[e])); }
        }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < ML; m++) { if (l + m * 128u < NE) { kv[next + place(l + m * 128u)] = ahead[m]; } }
        if (l < KB) { kscale[(~s & 1u) * KB + l] = ahead_scale; }
        barrier();
    }
    if (q0 >= end) { return; }
    vec2 f = 1.0 / subgroupClusteredAdd(sum, 4u);
    [[unroll]] for (uint d = 0u; d < VT; d++) {
        HAC r;
        [[unroll]] for (uint e = 0u; e < 8u; e++) { r[e] = float16_t(acc[d][e] * f[HALF(e)]); }
        coopMatStore(r, o.v, q0 * 1280u + h * 160u + d * 16u, 1280u, RM);
    }
}
