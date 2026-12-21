#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// The block indexer's scores (`matbench index`):
//   s[q][b] = bs[b] sum_h max(qs[q][h] (key[b] . query[q][h]), 0)
// with int8 keys and query heads (128 each, 4 heads), f16 scores. A
// subgroup computes 64 blocks x 4 BT queries: 4 x BT blocks of 16 keys x 16
// query heads. The sum over the heads is a product with a matrix that holds a
// head's scale in its query's column.
// Grid: x = blocks / (64 SG), y = queries / (4 BT).
layout(local_size_x_id = 1) in;
layout(constant_id = 0) const uint BT = 4;
layout(set = 0, binding = 0, std430) readonly buffer Kb { int8_t k[]; };
layout(set = 0, binding = 1, std430) readonly buffer Bs { float bs[]; };
layout(set = 0, binding = 2, std430) readonly buffer Qb { int8_t qq[]; };
// [queries / 4][16 heads][8]: a head's scale in column query % 8, else 0
layout(set = 0, binding = 3, std430) readonly buffer Eb { float16_t eh[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Sb { float16_t s[]; };
layout(push_constant) uniform Pc { uint nb; };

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
            coopMatLoad(x[j], qq, (q0 + j) * 2048u + d, 128u, CM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> a;
            coopMatLoad(a, k, (b0 + i * 16u) * 128u + d, 128u, RM);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(a, x[j], acc[i * BT + j]);
            }
        }
    }
    // two blocks of query heads = 8 queries, the columns of one output matrix
    [[unroll]] for (uint p = 0u; p < BT / 2u; p++) {
        coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseB> e[2];
        [[unroll]] for (uint j = 0u; j < 2u; j++) {
            coopMatLoad(e[j], eh, (q0 + 2u * p + j) * 128u, 8u, RM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            SACC z = SACC(0.0), c;
            [[unroll]] for (uint j = 0u; j < 2u; j++) {
                // An accumulator cannot be converted to a factor; copied element
                // by element, which relies on this driver giving both the same
                // element order (`matbench` checks the result). The values are
                // at most 128 * 127 * 127 / 64, which f16 holds.
                FACC f = FACC(acc[i * BT + 2u * p + j]);
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> r;
                [[unroll]] for (uint q = 0u; q < f.length(); q++) {
                    r[q] = float16_t(max(f[q], 0.0) * 0.015625);
                }
                z = coopMatMulAdd(r, e[j], z);
            }
            coopMatLoad(c, bs, b0 + i * 16u, 0u, CM);
            coopMatStore(coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>(z * c),
                s, (q0 / 2u + p) * 8u * nb + b0 + i * 16u, nb, CM);
        }
    }
}
