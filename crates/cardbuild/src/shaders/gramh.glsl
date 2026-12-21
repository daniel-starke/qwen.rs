#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// Second moments with products in f16 and sums in f32: h[a][b] += sum_t x[t][a] x[t][b] over `n`
// rows (a multiple of 16) of f32 `x` [..][K], for the blocks of 64 x 64 with a >= b.
// Grid: x = y = K / 64.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint K = 4096;
layout(push_constant) uniform Pc { F1 x; F1 h; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BF coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

void main() {
    uint a = gl_WorkGroupID.x * 64u, b = gl_WorkGroupID.y * 64u;
    if (b > a) { return; }
    ACC acc[16];
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        coopMatLoad(acc[i], h.v, (a + (i >> 2u) * 16u) * K + b + (i & 3u) * 16u, K, RM);
    }
    for (uint t = 0u; t < n; t += 16u) {
        BM q[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            BF f;
            coopMatLoad(f, x.v, t * K + b + j * 16u, K, RM);
            q[j] = BM(f);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            AF f;
            coopMatLoad(f, x.v, t * K + a + i * 16u, K, CM);
            AM p = AM(f);
            [[unroll]] for (uint j = 0u; j < 4u; j++) { acc[i * 4u + j] = coopMatMulAdd(p, q[j], acc[i * 4u + j]); }
        }
    }
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        coopMatStore(acc[i], h.v, (a + (i >> 2u) * 16u) * K + b + (i & 3u) * 16u, K, RM);
    }
}
