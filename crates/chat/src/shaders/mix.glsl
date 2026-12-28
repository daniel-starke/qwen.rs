#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// A hyper-connection's second matrix and the mix it weights, for a piece:
//   o[t][i] = 1/4 sum_c sigmoid(sum_k w[c][i][k] m[t][k]) xn[t][c][i] gain[c][i]
// m [n][256] f16, xn [n][4][2048] f16. A subgroup computes 16 columns i of
// all 4 streams for 16 BT positions.
// -DWF: w is f16, `unpack.glsl`'s.
// Grid: x = W / 16, y = positions / (16 BT).
#define K RANK
layout(local_size_x = 32) in;
layout(constant_id = 1) const uint BT = 4;
#ifdef WF
#define WB H1
#else
#define WB B1
#endif
layout(push_constant) uniform Pc { WB w; F1 rs; H1 m; H1 xn; F1 o; F1 gain; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

void main() {
    uint i0 = gl_WorkGroupID.x * 16u;
    uint t0 = gl_WorkGroupID.y * 16u * BT;
    FAC acc[4u * BT];
    [[unroll]] for (uint i = 0u; i < 4u * BT; i++) { acc[i] = FAC(0.0); }
    for (uint k = 0u; k < K; k += 16u) {
        BM b[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(b[j], m.v, (t0 + j * 16u) * K + k, K, CM);
        }
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
#ifdef WF
            AM a;
            coopMatLoad(a, w.v, (c * W + i0) * K + k, K, RM);
#else
            coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> q;
            coopMatLoad(q, w.v, (c * W + i0) * K + k, K, RM);
            AM a = AM(q);
#endif
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[c * BT + j] = coopMatMulAdd(a, b[j], acc[c * BT + j]);
            }
        }
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint t = t0 + j * 16u;
        FAC s = FAC(0.0);
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            FAC sr;
            coopMatLoad(sr, rs.v, c * W + i0, 0u, CM);
            FAC g = acc[c * BT + j] * sr, gc;
            coopMatLoad(gc, gain.v, c * W + i0, 0u, CM);
            HAC x;
            coopMatLoad(x, xn.v, t * 4u * W + c * W + i0, 4u * W, CM);
            [[unroll]] for (uint q = 0u; q < s.length(); q++) {
                s[q] += 0.25 * (float(x[q]) * gc[q]) / (1.0 + exp(-g[q]));
            }
        }
        coopMatStore(s, o.v, t * W + i0, W, CM);
    }
}
