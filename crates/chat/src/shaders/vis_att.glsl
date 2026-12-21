#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// The vision tower's attention, every patch to every patch, on the rows of
// `vis_rope.glsl`: `q`, `k`, `v` [16][all][80] f16 to `o` [all][16][80] f16.
// A subgroup takes 16 BQ queries of one head. It goes through the keys twice, for
// the largest score of each query and for the sums, and computes the scores
// both times: there are too many to keep.
// Grid: x = all / (16 BQ), y = heads.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint BQ = 2;
layout(push_constant) uniform Pc { H1 q; H1 k; H1 v; H1 o; uint all; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// (a matrix's lanes own other elements of it in another role, so the weights
// go through memory)
shared float16_t p[BQ * 256u];
shared float f[BQ * 256u];
shared float row[BQ * 16u];

void main() {
    uint h = gl_WorkGroupID.y, q0 = gl_WorkGroupID.x * 16u * BQ, l = gl_SubgroupInvocationID;
    uint head = h * all * 80u;
    AM a[BQ * 5u];
    ACC m[BQ], acc[BQ * 5u];
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        m[i] = ACC(-1e30);
        [[unroll]] for (uint d = 0u; d < 5u; d++) {
            coopMatLoad(a[i * 5u + d], q.v, head + (q0 + i * 16u) * 80u + d * 16u, 80u, RM);
            acc[i * 5u + d] = ACC(0.0);
        }
    }
    [[dont_unroll]] for (uint pass = 0u; pass < 2u; pass++) {
        for (uint t = 0u; t < all; t += 16u) {
            uint at = head + t * 80u;
            ACC s[BQ];
            [[unroll]] for (uint i = 0u; i < BQ; i++) { s[i] = ACC(0.0); }
            [[unroll]] for (uint d = 0u; d < 5u; d++) {
                BM b;
                coopMatLoad(b, k.v, at + d * 16u, 80u, CM);
                [[unroll]] for (uint i = 0u; i < BQ; i++) { s[i] = coopMatMulAdd(a[i * 5u + d], b, s[i]); }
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
            [[unroll]] for (uint d = 0u; d < 5u; d++) {
                BM b;
                coopMatLoad(b, v.v, at + d * 16u, 80u, RM);
                [[unroll]] for (uint i = 0u; i < BQ; i++) { acc[i * 5u + d] = coopMatMulAdd(w[i], b, acc[i * 5u + d]); }
            }
            barrier();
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
    [[unroll]] for (uint i = 0u; i < BQ; i++) { coopMatStore(acc[i * 5u + 4u], f, i * 256u, 16u, RM); }
    barrier();
    for (uint r = l; r < BQ * 16u; r += 32u) { row[r] = 1.0 / f[r * 16u + 8u]; }
    barrier();
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        ACC n;
        coopMatLoad(n, row, i * 16u, 0u, CM);
        [[unroll]] for (uint d = 0u; d < 5u; d++) {
            uint at = (q0 + i * 16u) * 1280u + h * 80u + d * 16u;
            coopMatStore(HAC(acc[i * 5u + d] * n), o.v, at, 1280u, RM);
        }
    }
}
