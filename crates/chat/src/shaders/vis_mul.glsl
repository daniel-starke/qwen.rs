#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// A matrix of the vision tower, f16 weights and inputs, sums in f32:
// y[t][r] = f(sum_k w[r][k] x[t][k] + b[r]), by ACT:
//   0  f16
//   1  f16, GELU (tanh form): the blocks'
//   2  f16, GELU (exact): the merger's
//   3  f32, added to what is there: the residual
//   4  f32
// A subgroup computes BR x BT blocks of 16 rows x 16 positions, so it writes
// up to the next multiple of 16 BT positions.
// Grid: x = rows / (16 BR), y = positions / (16 BT).
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint K = 1152;
layout(constant_id = 1) const uint ACT = 0;
layout(constant_id = 2) const uint BR = 4;
layout(constant_id = 3) const uint BT = 4;
layout(push_constant) uniform Pc { H1 w; F1 b; H1 x; F1 y; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

float gelu(float x) {
    if (ACT == 1u) {
        // (tanh is 1 long before its argument overflows)
        return 0.5 * x * (1.0 + tanh(clamp(0.7978845608 * (x + 0.044715 * x * x * x), -20.0, 20.0)));
    }
    // erf by Abramowitz and Stegun 7.1.26
    float a = abs(x) * 0.7071067812, t = 1.0 / (1.0 + 0.3275911 * a);
    float p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    // x (1 + erf) / 2; for x < 0 the small difference itself
    float q = 0.5 * p * exp(-a * a);
    return x < 0.0 ? x * q : x - x * q;
}

void main() {
    uint r0 = gl_WorkGroupID.x * 16u * BR, t0 = gl_WorkGroupID.y * 16u * BT;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        // stride 0: every column is the 16 rows' bias
        ACC c;
        coopMatLoad(c, b.v, r0 + i * 16u, 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) { acc[i * BT + j] = c; }
    }
    for (uint k = 0u; k < K; k += 16u) {
        BM bx[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) { coopMatLoad(bx[j], x.v, (t0 + j * 16u) * K + k, K, CM); }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            AM a;
            coopMatLoad(a, w.v, (r0 + i * 16u) * K + k, K, RM);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(a, bx[j], acc[i * BT + j]);
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            ACC o = acc[i * BT + j];
            uint at = (t0 + j * 16u) * rows + r0 + i * 16u;
            if (ACT == 1u || ACT == 2u) {
                [[unroll]] for (uint q = 0u; q < o.length(); q++) { o[q] = gelu(o[q]); }
            }
            if (ACT == 3u) {
                ACC v;
                coopMatLoad(v, y.v, at, rows, CM);
                o = o + v;
            }
            if (ACT >= 3u) {
                coopMatStore(o, y.v, at, rows, CM);
            } else {
                coopMatStore(HAC(o), H1(uvec2(y)).v, at, rows, CM);
            }
        }
    }
}
