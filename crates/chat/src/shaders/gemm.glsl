#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
// A dense matrix times the activations of a piece, on cooperative matrices:
// y[t][r] = rs[r] ts[t] sum_k w[r][k] x[t][k].
//   (none) int8 weights and activations
//   -DXF   int8 weights, f16 activations, no ts
//   -DWF   with XF: f16 weights, `unpack.glsl`'s
//   -DRT   f32 weights and activations, multiplied as f16, no scales
//   -DSM   the workgroup's subgroups take consecutive rows of the same
//          positions and share their activations, which go through shared
//          memory a step ahead (their loads bound the kernel otherwise). Two
//          or more subgroups. With -DXF too.
// A subgroup computes BR x BT blocks of 16 rows x 16 positions, so it writes
// up to the next multiple of 16 BT positions. Few rows of a wide matrix keep
// more of the card busy in PARTS sums over K / PARTS elements each,
// y[t][part][r], which the reader adds up.
// Grid: x = rows / (16 BR subgroups), y = positions / (16 BT), z = PARTS.
#if defined(XF) || defined(RT)
#define KS 16
#define WT float16_t
#define CT float
#define EB 2u
#else
#define EB 1u
#define KS 32
#define WT int8_t
#define CT int32_t
#endif
#ifdef XF
#define XB H1
#elif defined(RT)
#define XB F1
#else
#define XB B1
#endif
#ifdef RT
#define WB F1
#elif defined(WF)
#define WB H1
#else
#define WB B1
#endif
#ifdef SM
layout(local_size_x_id = 0) in;
#else
layout(local_size_x = 32) in;
#endif
layout(constant_id = 1) const uint K = 2048;
layout(constant_id = 2) const uint BR = 4;
layout(constant_id = 3) const uint BT = 4;
layout(constant_id = 4) const uint PARTS = 1;
#ifdef SM
// two steps' activations, 2 KS elements of 16 BT positions. A tile of 16 positions x 32 bytes lies
// in one piece: the lanes that load it are in each other's way where its rows lie apart. 16 bytes
// from one tile to the next (with a gap, for the stores' banks), of a step
const uint TS = 34u, NS = 2u * BT * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT positions][4] go
#define TO(i) ((((i) >> 6u) * 2u + (((i) & 3u) >> 1u)) * TS + (((i) >> 2u) & 15u) * 2u + ((i) & 1u))
#endif
layout(push_constant) uniform Pc { WB w; F1 rs; XB x; F1 ts; F1 y; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<CT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<WT, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<WT, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

void main() {
#ifdef SM
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 16u * BR;
    uint t0 = gl_WorkGroupID.y * 16u * BT;
#else
    uint r0 = gl_WorkGroupID.x * 16u * BR;
    uint t0 = gl_WorkGroupID.y * 16u * BT;
#endif
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(CT(0)); }
    const uint part = K / PARTS;
    uint k0 = gl_WorkGroupID.z * part;
#ifdef SM
    // 2 KS elements (64 bytes) of each activation row a step, loaded while
    // the step before computes
    U4 xv = U4(x);
    uint l = gl_LocalInvocationIndex, nl = gl_WorkGroupSize.x;
    const uint NX = 64u * BT;
    for (uint i = l; i < NX; i += nl) { xs[TO(i)] = xv.v[((t0 + (i >> 2u)) * K + k0) * EB / 16u + (i & 3u)]; }
    barrier();
    for (uint k = k0, s = 0u; k < k0 + part; k += 2u * KS, s++) {
        uint now_at = (s & 1u) != 0u ? NS : 0u, next_at = NS - now_at;
        uint kn = min(k + 2u * KS, k0 + part - 2u * KS);
        uvec4 ahead[4];
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * nl;
            if (i < NX) { ahead[m] = xv.v[((t0 + (i >> 2u)) * K + kn) * EB / 16u + (i & 3u)]; }
        }
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            BM bx[BT];
            [[unroll]] for (uint j = 0u; j < BT; j++) { coopMatLoad(bx[j], xs, now_at + (j * 2u + h) * TS, 2u, CM); }
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                AM a;
#if defined(XF) && !defined(WF)
                coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
                coopMatLoad(b, w.v, (r0 + i * 16u) * K + k + h * KS, K, RM);
                a = AM(b);
#else
                coopMatLoad(a, w.v, (r0 + i * 16u) * K + k + h * KS, K, RM);
#endif
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    acc[i * BT + j] = coopMatMulAdd(a, bx[j], acc[i * BT + j]);
                }
            }
        }
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * nl;
            if (i < NX) { xs[next_at + TO(i)] = ahead[m]; }
        }
        barrier();
    }
#else
    for (uint k = k0; k < k0 + part; k += KS) {
        BM bx[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            uint at = (t0 + j * 16u) * K + k;
#ifdef RT
            coopmat<float, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB> f;
            coopMatLoad(f, x.v, at, K, CM);
            bx[j] = BM(f);
#else
            coopMatLoad(bx[j], x.v, at, K, CM);
#endif
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            AM a;
            uint at = (r0 + i * 16u) * K + k;
#ifdef RT
            coopmat<float, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> f;
            coopMatLoad(f, w.v, at, K, RM);
            a = AM(f);
#elif defined(XF) && !defined(WF)
            coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
            coopMatLoad(b, w.v, at, K, RM);
            a = AM(b);
#else
            coopMatLoad(a, w.v, at, K, RM);
#endif
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(a, bx[j], acc[i * BT + j]);
            }
        }
    }
#endif
    [[unroll]] for (uint i = 0u; i < BR; i++) {
#ifndef RT
        FAC sr;
        // stride 0: every column is the 16 rows' scales
        coopMatLoad(sr, rs.v, r0 + i * 16u, 0u, CM);
#endif
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            FAC o = FAC(acc[i * BT + j]);
#ifndef RT
            o = o * sr;
#ifndef XF
            FAC st;
            coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
            o = o * st;
#endif
#endif
            uint at = ((t0 + j * 16u) * PARTS + gl_WorkGroupID.z) * rows + r0 + i * 16u;
            coopMatStore(o, y.v, at, rows * PARTS, CM);
        }
    }
}
