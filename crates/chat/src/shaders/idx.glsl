#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// The block indexer's scores:
//   s[q][b] = bs[b] sum_h max(qs[q][h] (key[b] . query[q][h]), 0)
// with int8 keys and query heads (128 each, 4 heads), f16 scores. A
// subgroup computes 64 blocks x 4 BT queries: 4 x BT blocks of 16 keys x 16
// query heads. The sum over the heads is a product with a matrix that holds a
// head's scale in its query's column: eh [queries / 4][16 heads][8], else 0.
// Grid: x = blocks / (64 SG), y = queries / (4 BT).
layout(local_size_x_id = 1) in;
layout(constant_id = 0) const uint BT = 4;
// `nb`: blocks of a query's row of scores.
layout(push_constant) uniform Pc { B1 k; F1 bs; B1 qq; H1 eh; H1 s; uint nb; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define SACC coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define FACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

void main() {
    uint b0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 64u;
    uint q0 = gl_WorkGroupID.y * BT;
    IACC acc[4u * BT];
    [[unroll]] for (uint i = 0u; i < 4u * BT; i++) { acc[i] = IACC(0); }
    [[unroll]] for (uint d = 0u; d < 128u; d += 32u) {
        coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB> x[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(x[j], qq.v, (q0 + j) * 2048u + d, 128u, CM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a;
            coopMatLoad(a, k.v, (b0 + i * 16u) * 128u + d, 128u, RM);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(a, x[j], acc[i * BT + j]);
            }
        }
    }
    // two blocks of query heads = 8 queries, the columns of one output matrix
    [[unroll]] for (uint p = 0u; p < BT / 2u; p++) {
        coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseB> e[2];
        [[unroll]] for (uint j = 0u; j < 2u; j++) {
            coopMatLoad(e[j], eh.v, (q0 + 2u * p + j) * 128u, 8u, RM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            SACC z = SACC(0.0), c;
            [[unroll]] for (uint j = 0u; j < 2u; j++) {
                // An accumulator cannot be converted to a factor; copied element
                // by element, which relies on this driver giving both the same
                // element order (`q4layers` checks the blocks chosen). The values are
                // at most 128 * 127 * 127 / 64, which f16 holds.
                FACC f = FACC(acc[i * BT + 2u * p + j]);
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> r;
                [[unroll]] for (uint q = 0u; q < f.length(); q++) {
                    r[q] = float16_t(max(f[q], 0.0) * 0.015625);
                }
                z = coopMatMulAdd(r, e[j], z);
            }
            coopMatLoad(c, bs.v, b0 + i * 16u, 0u, CM);
            coopMatStore(coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(z * c),
                s.v, (q0 / 2u + p) * 8u * nb + b0 + i * 16u, nb, CM);
        }
    }
}
