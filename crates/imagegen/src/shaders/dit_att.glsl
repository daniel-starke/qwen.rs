#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// The transformer's attention on the rows of `dit_qkv.glsl`: queries `q`
// [32][qs][144] (rows `qoff` on) against two ranges of keys, `k0` / `v0`
// [32 / G][s0][144] (the first `n0` rows) and `k1` / `v1` [32][s1][144] (the first
// `n1`), to `o` [qs][A] f16. With `causal`, query row r sees the keys of the
// first range up to row r only (the prompt's rows; queries and keys of one
// pass). A subgroup takes 16 BQ queries of one head and goes through the keys
// twice, for the largest score of each query and for the sums. Channel 128 of
// the values is 1, so the sums of the weights come out with the products.
// Rows of `o` up to the next multiple of 16 BQ are written too.
// Grid: x = queries / (16 BQ), y = heads.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint BQ = 1;
// heads of the queries that share a head of the keys
layout(constant_id = 1) const uint G = 1;
// width of a row of `o`
layout(constant_id = 2) const uint A = 4096;
layout(push_constant) uniform Pc { H1 q; H1 k0; H1 v0; H1 k1; H1 v1; H1 o; uint qs; uint qoff; uint s0; uint n0; uint s1; uint n1; uint causal; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

shared float16_t p[BQ * 256u];
shared float f[BQ * 256u];
shared float row[BQ * 16u];

void main() {
    uint h = gl_WorkGroupID.y, q0 = qoff + gl_WorkGroupID.x * 16u * BQ, l = gl_SubgroupInvocationID;
    AM a[BQ * 8u];
    ACC m[BQ], acc[BQ * 9u];
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        m[i] = ACC(-1e30);
        [[unroll]] for (uint d = 0u; d < 8u; d++) {
            coopMatLoad(a[i * 8u + d], q.v, (h * qs + q0 + i * 16u) * 144u + d * 16u, 144u, RM);
        }
        [[unroll]] for (uint d = 0u; d < 9u; d++) { acc[i * 9u + d] = ACC(0.0); }
    }
    [[dont_unroll]] for (uint pass = 0u; pass < 2u; pass++) {
        [[dont_unroll]] for (uint r = 0u; r < 2u; r++) {
            uint nk = r == 0u ? n0 : n1, ks = r == 0u ? s0 : s1;
            bool cz = causal != 0u && r == 0u;
            uint end = cz ? min(nk, q0 + 16u * BQ) : nk;
            for (uint t = 0u; t < end; t += 16u) {
                uint at = (h / G * ks + t) * 144u;
                ACC s[BQ];
                [[unroll]] for (uint i = 0u; i < BQ; i++) { s[i] = ACC(0.0); }
                [[unroll]] for (uint d = 0u; d < 8u; d++) {
                    BM b;
                    if (r == 0u) { coopMatLoad(b, k0.v, at + d * 16u, 144u, CM); }
                    else { coopMatLoad(b, k1.v, at + d * 16u, 144u, CM); }
                    [[unroll]] for (uint i = 0u; i < BQ; i++) { s[i] = coopMatMulAdd(a[i * 8u + d], b, s[i]); }
                }
                // keys past the range, and with `causal` past the query
                if (t + 16u > nk || (cz && t + 15u > q0)) {
                    barrier();
                    for (uint e = l; e < BQ * 256u; e += 32u) {
                        uint key = t + (e & 15u), qr = q0 + (e >> 4u);
                        f[e] = key >= nk || (cz && key > qr) ? -1e30 : 0.0;
                    }
                    barrier();
                    [[unroll]] for (uint i = 0u; i < BQ; i++) {
                        ACC mk;
                        coopMatLoad(mk, f, i * 256u, 16u, RM);
                        s[i] = s[i] + mk;
                    }
                    barrier();
                }
                if (pass == 0u) {
                    [[unroll]] for (uint i = 0u; i < BQ; i++) {
                        [[unroll]] for (uint e = 0u; e < s[i].length(); e++) { m[i][e] = max(m[i][e], s[i][e]); }
                    }
                    continue;
                }
                [[unroll]] for (uint i = 0u; i < BQ; i++) {
                    [[unroll]] for (uint e = 0u; e < s[i].length(); e++) { s[i][e] = exp(s[i][e] - m[i][e]); }
                    coopMatStore(HAC(s[i]), p, i * 256u, 16u, RM);
                }
                barrier();
                AM w[BQ];
                [[unroll]] for (uint i = 0u; i < BQ; i++) { coopMatLoad(w[i], p, i * 256u, 16u, RM); }
                [[unroll]] for (uint d = 0u; d < 9u; d++) {
                    BM b;
                    if (r == 0u) { coopMatLoad(b, v0.v, at + d * 16u, 144u, RM); }
                    else { coopMatLoad(b, v1.v, at + d * 16u, 144u, RM); }
                    [[unroll]] for (uint i = 0u; i < BQ; i++) { acc[i * 9u + d] = coopMatMulAdd(w[i], b, acc[i * 9u + d]); }
                }
                barrier();
            }
        }
        if (pass == 0u) {
            [[unroll]] for (uint i = 0u; i < BQ; i++) { coopMatStore(m[i], f, i * 256u, 16u, RM); }
            barrier();
            for (uint r = l; r < BQ * 16u; r += 32u) {
                float x = f[r * 16u];
                [[unroll]] for (uint e = 1u; e < 16u; e++) { x = max(x, f[r * 16u + e]); }
                row[r] = x;
            }
            barrier();
            // stride 0: every column is the 16 rows' value
            [[unroll]] for (uint i = 0u; i < BQ; i++) { coopMatLoad(m[i], row, i * 16u, 0u, CM); }
            barrier();
        }
    }
    [[unroll]] for (uint i = 0u; i < BQ; i++) { coopMatStore(acc[i * 9u + 8u], f, i * 256u, 16u, RM); }
    barrier();
    for (uint r = l; r < BQ * 16u; r += 32u) { row[r] = 1.0 / f[r * 16u]; }
    barrier();
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        ACC n;
        coopMatLoad(n, row, i * 16u, 0u, CM);
        [[unroll]] for (uint d = 0u; d < 8u; d++) {
            uint at = (q0 + i * 16u) * A + h * 128u + d * 16u;
            coopMatStore(HAC(acc[i * 9u + d] * n), o.v, at, A, RM);
        }
    }
}
