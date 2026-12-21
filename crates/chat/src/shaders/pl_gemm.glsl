#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "trellis.glsl"
// A dense matrix in the trellis code (one code, every row a group of its own: rows of more than
// 4096 weights) times the int8 activations of a piece:
//   y[t][r] = rs[r] ts[t] sum_k w[r][k] x[t][k],
// the same sums and the same order of the factors as `pl_gemv.glsl`, so the same bits.
// Of every 32 elements of an activation row the 16 even ones come first (`act.glsl`'s OUT 3).
// A subgroup computes 16 BR rows x 16 BT positions; the workgroup's four share the activations,
// which go through shared memory 64 elements of each row a step, loaded while the step before
// computes. Positions up to the next multiple of 16 BT are written.
// Grid: x = rows / (64 BR), y = positions / (16 BT).
#define KS 32
layout(local_size_x = 128) in;
const uint NL = 128u;
// 16 rows of these a subgroup
layout(constant_id = 3) const uint BR = 4;
layout(constant_id = 0) const uint K = 5120;
layout(constant_id = 1) const uint BT = 4;
// the results are f16, else f32
layout(constant_id = 2) const bool HALF = false;
layout(push_constant) uniform Pc { Bytes w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };
shared uvec4 xs[128u * BT];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define UM coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

// 16 bytes of a step, entry i: position i / 4, its even elements in the first two
uvec4 part(uint t0, uint k, uint i) {
    uint q = (i & 1u) << 1u | (i & 2u) >> 1u;
    return x.v[((t0 + (i >> 2u)) * K + k) / 16u + q];
}

void main() {
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 16u * BR;
    uint t0 = gl_WorkGroupID.y * 16u * BT, l = gl_LocalInvocationIndex;
    const uint NX = 64u * BT;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0); }
    // the codes of this step and of the next one
    UM now[BR], nx;
    [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(now[i], w.v, (r0 + i * 16u) * (K / 2u), K / 2u, RM); }
    [[unroll]] for (uint m = 0u; m < 4u; m++) {
        uint i = l + m * NL;
        if (i < NX) { xs[i] = part(t0, 0u, i); }
    }
    barrier();
    for (uint k = 0u; k < K; k += 2u * KS) {
        uint now_at = (k & 64u) * BT, next_at = NX - now_at;
        uint kn = min(k + 2u * KS, K - 2u * KS);
        uvec4 ahead[4];
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * NL;
            if (i < NX) { ahead[m] = part(t0, kn, i); }
        }
        BM be[BT], bo[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], xs, now_at + j * 64u, 4u, CM);
            coopMatLoad(bo[j], xs, now_at + j * 64u + 2u, 4u, CM);
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            // (a chain's last byte follows itself)
            uint at = min(k / 2u + KS, K / 2u - KS);
            coopMatLoad(nx, w.v, (r0 + i * 16u) * (K / 2u) + at, K / 2u, RM);
            AM lo, hi;
            [[unroll]] for (uint q = 0u; q < nx.length(); q++) {
                uint b = pair(uint(now[i][q]) | (uint(nx[q]) << 8u));
                lo[q] = int8_t(b);
                hi[q] = int8_t(b >> 16u);
            }
            now[i] = nx;
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(lo, be[j], acc[i * BT + j]);
                acc[i * BT + j] = coopMatMulAdd(hi, bo[j], acc[i * BT + j]);
            }
        }
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * NL;
            if (i < NX) { xs[next_at + i] = ahead[m]; }
        }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        FAC sr;
        // stride 0: every column is the 16 rows' scales
        coopMatLoad(sr, rs.v, r0 + i * 16u, 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            FAC st;
            coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
            FAC o = FAC(acc[i * BT + j]) * sr;
            o = o * st;
            uint at = (t0 + j * 16u) * rows + r0 + i * 16u;
            if (HALF) { coopMatStore(HAC(o), H1(uvec2(y)).v, at, rows, CM); } else { coopMatStore(o, y.v, at, rows, CM); }
        }
    }
}
