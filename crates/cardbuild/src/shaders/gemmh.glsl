#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// C[i][j] = sum_t A[i][t] B[j][t] for i < m, j < n, t < k of f32 matrices, rows `ld*` floats apart, with
// products in f16 and sums in f32. With TB B is stored transposed (B[t][j]). With REST the product is
// subtracted from C, only in the tiles that reach its lower triangle. `m`, `n`, `k` and the row distances:
// multiples of 16.
// A subgroup computes 64 x 64 elements.
// Grid: ceil(m / 64), ceil(n / 64).
layout(local_size_x = 32) in;
layout(constant_id = 0) const bool TB = false;
layout(constant_id = 1) const bool REST = false;
layout(push_constant) uniform Pc { F1 a; F1 b; F1 c; uint lda; uint ldb; uint ldc; uint m; uint n; uint k; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

void main() {
    uint i0 = gl_WorkGroupID.x * 64u, j0 = gl_WorkGroupID.y * 64u;
    if (REST && j0 > i0) { return; }
    // (tiles of 16 that are there)
    uint ni = min((m - i0) / 16u, 4u), nj = min((n - j0) / 16u, 4u);
    ACC acc[16];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            acc[i * 4u + j] = ACC(0.0);
            if (REST && i < ni && j < nj) { coopMatLoad(acc[i * 4u + j], c.v, (i0 + i * 16u) * ldc + j0 + j * 16u, ldc, RM); }
        }
    }
    for (uint t = 0u; t < k; t += 16u) {
        BM q[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            if (j < nj) {
                BF f;
                if (TB) { coopMatLoad(f, b.v, t * ldb + j0 + j * 16u, ldb, RM); }
                else { coopMatLoad(f, b.v, (j0 + j * 16u) * ldb + t, ldb, CM); }
                q[j] = BM(f);
            }
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            if (i < ni) {
                AF f;
                coopMatLoad(f, a.v, (i0 + i * 16u) * lda + t, lda, RM);
                AM p = REST ? -AM(f) : AM(f);
                [[unroll]] for (uint j = 0u; j < 4u; j++) { acc[i * 4u + j] = coopMatMulAdd(p, q[j], acc[i * 4u + j]); }
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            if (i < ni && j < nj) { coopMatStore(acc[i * 4u + j], c.v, (i0 + i * 16u) * ldc + j0 + j * 16u, ldc, RM); }
        }
    }
}
