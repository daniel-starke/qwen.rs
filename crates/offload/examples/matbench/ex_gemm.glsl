#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_GOOGLE_include_directive : require
#pragma use_vulkan_memory_model
// The routed experts' products of a prefill piece (`matbench expert`), on
// `gemm_cm.glsl`'s int4 form: 4 x BT blocks of 16 rows x 16 tokens a
// subgroup.
//
//   -DGU  gate and up with SwiGLU between: h = silu(gate x) * (up x), f16.
//         A subgroup computes 32 gate rows and the same 32 up rows.
//   else  down: d = down h, f16
//   -DTC  weights in a trellis code (`trellis.glsl`)
//   -DXF  f16 activations, else int8 ones with a scale per row, in the basis
//         of a Hadamard transform (the weights are held in it too)
//
// An expert is 1.5 MiB, in VRAM or host memory, wherever the table `at` says:
// gate [512][K / 2], up [512][K / 2], down [K][256].
// The gate and up rows are stored in the order down wants its activation
// (even, then odd elements per 64), so h needs no reordering.
// A tile is (expert, first activation row); its 16 BT rows are one
// expert's. Grid: x = rows of a half / (32 SG) or K / (64 SG), y = tiles
// from `first` on. The subgroups of a workgroup take the tile's activations
// from shared memory (int8 only), loaded while the step before computes. 128
// invocations.
#define FE 512u
#define D 2048u
#ifdef GU
#define K D
#else
#define K FE
#endif
#ifdef XF
#define KS 16
#define WT float16_t
#define CT float
#else
#define KS 32
#define WT int8_t
#define CT int32_t
#endif
layout(local_size_x_id = 1) in;
layout(constant_id = 0) const uint BT = 4;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Expert { uint8_t w[]; };
layout(set = 0, binding = 0, std430) readonly buffer At { uvec2 at[]; };
layout(set = 0, binding = 1, std430) readonly buffer X { WT x[]; };
layout(set = 0, binding = 1, std430) readonly buffer XU { uvec4 xu[]; };
// two steps' activations, each tile of 16 rows x 32 elements in one piece (a load takes longer
// where its rows lie apart); 16 bytes from one tile to the next, of a step
const uint TS = 34u, NS = 8u * TS;
shared uvec4 bs[2u * NS];
// where 16 bytes i = [16 BT rows][4] go
#define TO(i) ((((i) >> 6u) * 2u + (((i) & 3u) >> 1u)) * TS + (((i) >> 2u) & 15u) * 2u + ((i) & 1u))
layout(set = 0, binding = 2, std430) writeonly buffer O { float16_t o[]; };
layout(set = 0, binding = 3, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 4, std430) readonly buffer Ts { float ts[]; };
layout(set = 0, binding = 5, std430) readonly buffer Tiles { uvec2 tile[]; };
layout(push_constant) uniform Pc { uint first; };

#ifdef TC
#include "../../../chat/src/shaders/trellis.glsl"
#ifdef GU
// the row that follows `r` in its group, or `r`, the last one
uint follow(uint r) { return (r & 16u) == 0u ? r + 16u : r < FE ? r - 16u + FE : r; }
#else
uint follow(uint r) { return (r & 240u) == 240u ? r : r + 16u; }
#endif
#endif
#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<CT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<WT, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<WT, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

FAC scaled(ACC a, uint row, uint t) {
    FAC s;
    // stride 0: every column is the 16 rows' scales
    coopMatLoad(s, rs, row, 0u, CM);
    FAC f = FAC(a) * s;
#ifndef XF
    coopMatLoad(s, ts, t, 0u, RM);
    f = f * s;
#endif
    return f;
}

void main() {
    uvec2 tl = tile[first + gl_WorkGroupID.y];
    uint e = tl.x, t0 = tl.y, x0 = t0 * K;
    Expert ex = Expert(at[e]);
    uint g = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
#ifdef GU
    uint r0 = g * 32u;
#define ROW(i) (r0 + ((i) & 1u) * 16u + ((i) >> 1u) * FE)
    uint wb = 0u, sb = e * (2u * FE + D);
#else
    uint r0 = g * 64u;
#define ROW(i) (r0 + (i) * 16u)
    uint wb = 2u * FE * (D / 2u), sb = e * (2u * FE + D) + 2u * FE;
#endif
    ACC acc[4u * BT];
    [[unroll]] for (uint i = 0u; i < 4u * BT; i++) { acc[i] = ACC(CT(0)); }
#ifdef TC
    coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> now[4], nx;
    [[unroll]] for (uint i = 0u; i < 4u; i++) { coopMatLoad(now[i], ex.w, wb + ROW(i) * (K / 2u), K / 2u, RM); }
#endif
#ifndef XF
    uint lane = gl_LocalInvocationIndex, nl = gl_WorkGroupSize.x;
    // chunk 0 into buffer 0: 16 BT positions x 4 uvec4
    for (uint i = lane; i < 64u * BT; i += nl) {
        bs[TO(i)] = xu[(x0 + (i >> 2u) * K) / 16u + (i & 3u)];
    }
    barrier();
#endif
    for (uint k = 0u; k < K; k += 2u * KS) {
        BM be[BT], bo[BT];
#ifdef XF
        uint ke = (k & ~63u) + (k & 63u) / 2u;
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], x, x0 + j * 16u * K + ke, K, CM);
            coopMatLoad(bo[j], x, x0 + j * 16u * K + ke + 32u, K, CM);
        }
#else
        uint cur = (k & 64u) != 0u ? NS : 0u, oth = NS - cur;
        uint kn = min(k + 64u, K - 64u);
        uvec4 tmp[2];
        [[unroll]] for (uint m = 0u; m < 2u; m++) {
            uint i = lane + m * nl;
            if (i < 64u * BT) { tmp[m] = xu[(x0 + (i >> 2u) * K + kn) / 16u + (i & 3u)]; }
        }
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], bs, cur + j * 2u * TS, 2u, CM);
            coopMatLoad(bo[j], bs, cur + (j * 2u + 1u) * TS, 2u, CM);
        }
#endif
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> l8, h8;
#ifdef TC
            // where what follows starts in the row, or the group's next row
            uint r = ROW(i), at = k / 2u + KS;
            if (at == K / 2u) {
                r = follow(r);
                at = r == ROW(i) ? k / 2u : 0u;
            }
            coopMatLoad(nx, ex.w, wb + r * (K / 2u) + at, K / 2u, RM);
            [[unroll]] for (uint q = 0u; q < nx.length(); q++) {
                uint b = pair(uint(now[i][q]) | (uint(nx[q]) << 8u));
                l8[q] = int8_t(b);
                h8[q] = int8_t(b >> 16u);
            }
            now[i] = nx;
#else
            coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
            coopMatLoad(b, ex.w, wb + ROW(i) * (K / 2u) + k / 2u, K / 2u, RM);
            [[unroll]] for (uint q = 0u; q < b.length(); q++) {
                int v = int(uint(b[q]) << 24u);
                l8[q] = int8_t((v << 4) >> 28);
                h8[q] = int8_t(v >> 28);
            }
#endif
            AM lo = AM(l8), hi = AM(h8);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(lo, be[j], acc[i * BT + j]);
                acc[i * BT + j] = coopMatMulAdd(hi, bo[j], acc[i * BT + j]);
            }
        }
#ifndef XF
        [[unroll]] for (uint m = 0u; m < 2u; m++) {
            uint i = lane + m * nl;
            if (i < 64u * BT) { bs[oth + TO(i)] = tmp[m]; }
        }
        barrier();
#endif
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint t = t0 + j * 16u;
#ifdef GU
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            FAC a = scaled(acc[i * BT + j], sb + ROW(i), t);
            FAC u = scaled(acc[(i + 2u) * BT + j], sb + ROW(i + 2u), t);
            [[unroll]] for (uint q = 0u; q < a.length(); q++) {
                a[q] = a[q] / (1.0 + exp(-a[q])) * u[q];
            }
            coopMatStore(HAC(a), o, t * FE + ROW(i), FE, CM);
        }
#else
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            coopMatStore(HAC(scaled(acc[i * BT + j], sb + ROW(i), t)), o, t * D + ROW(i), D, CM);
        }
#endif
    }
}
