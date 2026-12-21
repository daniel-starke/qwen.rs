#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// GEMM on subgroup cooperative matrices (`matbench gemm`):
// y[e][t][r] = rs[e][r] ts[t] sum_k w[e][r][k] x[t][k].
//
//   -DW4  int4 weights (low nibble = element 2k, two's complement), else int8
//   -DXF  f16 activations and f16 products summed in f32, else int8 and int32
//
// With W4 the activation of every 64 elements is stored as its 32 even
// elements, then its 32 odd ones, so one byte matrix of weights splits into
// two matrices that pair with it. A subgroup computes BR x BT blocks of
// 16 rows x N tokens; a K step loads BR weight and BT activation blocks.
// Grid: x = rows / (16 BR SG), y = tokens / (N BT), z = experts; the SG
// subgroups of a workgroup take consecutive rows.
#ifdef XF
#define KS 16
#define WT float16_t
#define CT float
#else
#define KS 32
#define WT int8_t
#define CT int32_t
#endif
layout(local_size_x_id = 5) in;
layout(constant_id = 0) const uint K = 2048;
layout(constant_id = 1) const uint ROWS = 1024;
layout(constant_id = 2) const uint BR = 2;
layout(constant_id = 3) const uint BT = 2;
layout(constant_id = 4) const uint N = 16;

#ifdef W4
layout(set = 0, binding = 0, std430) readonly buffer W { uint8_t w[]; };
#else
layout(set = 0, binding = 0, std430) readonly buffer W { int8_t w[]; };
#endif
layout(set = 0, binding = 1, std430) readonly buffer X { WT x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 3, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 4, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint tokens; uint xmask; };

#define USE gl_MatrixUseA
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<CT, gl_ScopeSubgroup, 16, N, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, N, gl_MatrixUseAccumulator>
#define AM coopmat<WT, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<WT, gl_ScopeSubgroup, KS, N, gl_MatrixUseB>

void main() {
    uint e = gl_WorkGroupID.z;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 16u * BR;
    uint t0 = gl_WorkGroupID.y * N * BT;
    uint x0 = ((e * tokens + t0) & xmask) * K;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(CT(0)); }
#ifdef W4
    uint wb = (e * ROWS + r0) * (K / 2u);
    for (uint k = 0u; k < K; k += 2u * KS) {
        BM be[BT], bo[BT];
        // f16: 16 of the 32 even elements, then the same 16 odd ones
        uint ke = (k & ~63u) + (k & 63u) / 2u;
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], x, x0 + j * N * K + ke, K, CM);
            coopMatLoad(bo[j], x, x0 + j * N * K + ke + 32u, K, CM);
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
            coopMatLoad(b, w, wb + i * 16u * (K / 2u) + k / 2u, K / 2u, RM);
            // split in int8 matrices of the same shape: which element an
            // index means depends on the component type
            coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> l8, h8;
            [[unroll]] for (uint q = 0u; q < b.length(); q++) {
                int v = int(uint(b[q]) << 24u);
                l8[q] = int8_t((v << 4) >> 28);
                h8[q] = int8_t(v >> 28);
            }
            AM lo = AM(l8), hi = AM(h8);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(lo, be[j], acc[i * BT + j]);
                acc[i * BT + j] = coopMatMulAdd(hi, bo[j], acc[i * BT + j]);
            }
        }
    }
#else
    uint wb = (e * ROWS + r0) * K;
    for (uint k = 0u; k < K; k += KS) {
        BM bx[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(bx[j], x, x0 + j * N * K + k, K, CM);
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            AM a;
#ifdef XF
            coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
            coopMatLoad(b, w, wb + i * 16u * K + k, K, RM);
            a = AM(b);
#else
            coopMatLoad(a, w, wb + i * 16u * K + k, K, RM);
#endif
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(a, bx[j], acc[i * BT + j]);
            }
        }
    }
#endif
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        FAC sr;
        // stride 0: every column is the 16 rows' scales
        coopMatLoad(sr, rs, e * ROWS + r0 + i * 16u, 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            FAC st;
            coopMatLoad(st, ts, ((e * tokens + t0) & xmask) + j * N, 0u, RM);
            FAC o = FAC(acc[i * BT + j]) * sr * st;
            coopMatStore(o, y, (e * tokens + t0 + j * N) * ROWS + r0 + i * 16u, ROWS, CM);
        }
    }
}
