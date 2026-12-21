#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// y[t][r] = sum_k x[t][k] w[r][k] with products in f16 and sums in f32: f32 `x` [..][K], f16 `w`
// [rows][K], f32 `y` [..][rows]. The subgroups of a workgroup take 64 rows each of the same 64
// positions and share their activations, which go through shared memory a step of 64 elements
// ahead. Positions up to the next multiple of 64 are read and written.
// Grid: x = rows / 256, y = positions / 64.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 4096;
layout(buffer_reference, std430, buffer_reference_align = 16) buffer H1 { float16_t v[]; };
layout(push_constant) uniform Pc { V4 x; H1 w; F1 y; uint rows; };

// [2 steps][64 positions][64 elements], 8 of them a value
#define NX 512u
shared uvec4 xs[2u * NX];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

uvec2 half4(vec4 v) { return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw)); }

uvec4 src(uint t0, uint i, uint k) {
    uint at = ((t0 + (i >> 3u)) * K + k) / 4u + (i & 7u) * 2u;
    return uvec4(half4(x.v[at]), half4(x.v[at + 1u]));
}

void main() {
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 64u;
    uint t0 = gl_WorkGroupID.y * 64u, l = gl_LocalInvocationIndex;
    ACC acc[16];
    [[unroll]] for (uint i = 0u; i < 16u; i++) { acc[i] = ACC(0.0); }
    [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[l + m * 128u] = src(t0, l + m * 128u, 0u); }
    barrier();
    for (uint k = 0u; k < K; k += 64u) {
        uint at = (k & 64u) * (NX / 64u), next = NX - at, kn = min(k + 64u, K - 64u);
        uvec4 ahead[NX / 128u];
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { ahead[m] = src(t0, l + m * 128u, kn); }
        [[unroll]] for (uint u = 0u; u < 4u; u++) {
            BM b[4];
            [[unroll]] for (uint j = 0u; j < 4u; j++) { coopMatLoad(b[j], xs, at + j * 128u + u * 2u, 8u, CM); }
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                AM a;
                coopMatLoad(a, w.v, (r0 + i * 16u) * K + k + u * 16u, K, RM);
                [[unroll]] for (uint j = 0u; j < 4u; j++) { acc[i * 4u + j] = coopMatMulAdd(a, b[j], acc[i * 4u + j]); }
            }
        }
        barrier();
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[next + l + m * 128u] = ahead[m]; }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            coopMatStore(acc[i * 4u + j], y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM);
        }
    }
}
