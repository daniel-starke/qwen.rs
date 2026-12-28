#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "trellis.glsl"
// A dense matrix in the trellis code (one code) times the int8 activations of a piece:
//   y[t][r] = rs[r] ts[t] sum_k w[r][k] x[t][k],
// the same sums and the same order of the factors as `pl_gemv.glsl`, so the same bits.
// Of every 32 elements of an activation row the 16 even ones come first (`act.glsl`'s OUT 3).
// A subgroup computes 16 BR rows x 16 BT positions; the workgroup's four share the activations.
// A step is 64 columns. Its activations go through shared memory, loaded while the step before computes. The
// weights do not (`words.glsl`).
// Positions up to the next multiple of 16 BT are written.
// Rows of 4096 weights or fewer share their chains with the ones 16 further on, SPAN rows a chain
// (`cardbuild::qwen4::trellis::span`), and the matrix has a multiple of 16 SPAN rows.
// Grid: x = a run of rows / (64 BR), y = positions / (16 BT), z = runs. All positions go over a run
// before the next one, so that its weights stay in the L2 cache.
layout(local_size_x = 128) in;
const uint NL = 128u;
// 16 rows of these a subgroup
layout(constant_id = 2) const uint BR = 4;
layout(constant_id = 0) const uint K = 5120;
layout(constant_id = 1) const uint BT = 4;
#ifdef GLU
// With -DGLU gate `w` and up `w2`, of as many rows, and of their results the SwiGLU, f16 times 1 / 64, for
// `pl_mid.glsl`: a subgroup has half of its rows of the one and half of the other.
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; H1 y; uint rows; uint pad; U4 w2; F1 rs2; };
#define PAIRS (BR / 2u)
#else
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };
#define PAIRS BR
#endif
// (no gap between tiles: with one, whatever its size, this kernel is 4 to 9 % slower)
const uint TS = 32u;
#include "pl_code.glsl"
#include "words.glsl"
#ifdef GLU
#include "glu.glsl"
#endif
// Two steps' activations. A tile of 16 positions x 32 elements lies in one piece: the lanes that load it are
// in each other's way where its rows lie apart. 16 bytes of a step
const uint NS = 2u * BT * TS;
shared uvec4 xs[2u * NS];

#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define BM coopmat<int8_t, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

// the codes of a lane's elements for this step and for the next one, activations of the step to come
uvec4 now[BR], nx[BR], ahead[4];

// to the half b of shared memory
void stage(uint b) {
    uint l = LANE;
    [[unroll]] for (uint m = 0u; m < 4u; m++) {
        uint i = l + m * NL;
        if (i < 64u * BT) { xs[b * NS + to(i)] = ahead[m]; }
    }
}

// the codes of step s for a lane's elements of block i of the subgroup's rows
uvec4 own(uint r0, uint i, uint s) {
#ifdef GLU
    U1 c = U1(uvec2(i < PAIRS ? w : w2));
    uvec2 at = place(r0 + i % PAIRS * 16u + ROW_OF, s);
#else
    U1 c = U1(uvec2(w));
    uvec2 at = place(r0 + i * 16u + ROW_OF, s);
#endif
    return words(c, at.x * (K / 8u) + at.y * 8u + WORD_OF, K / 8u);
}

void main() {
    uint l = LANE, t0 = gl_WorkGroupID.y * 16u * BT;
    uint r0 = ((gl_WorkGroupID.z * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 4u + gl_SubgroupID) * 16u * PAIRS;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0); }
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        now[i] = own(r0, i, 0u);
        nx[i] = own(r0, i, 1u);
    }
    [[unroll]] for (uint m = 0u; m < 4u; m++) {
        uint i = l + m * NL;
        if (i < 64u * BT) { ahead[m] = part(t0, 0u, i); }
    }
    stage(0u);
    barrier();
    for (uint s = 0u; s < STEPS; s++) {
        uint b = s & 1u;
        // (this order: with the codes first the kernel is 4 % slower)
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * NL;
            if (i < 64u * BT) { ahead[m] = part(t0, min(s + 1u, STEPS - 1u), i); }
        }
        uvec4 codes[BR];
        [[unroll]] for (uint i = 0u; i < BR; i++) { codes[i] = own(r0, i, s + 2u); }
        BM be[BT], bo[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], xs, b * NS + j * 2u * TS, 2u, CM);
            coopMatLoad(bo[j], xs, b * NS + (j * 2u + 1u) * TS, 2u, CM);
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uvec4 even, odd;
            levels(now[i], nx[i], even, odd);
            now[i] = nx[i];
            nx[i] = codes[i];
            AM lo = made(even), hi = made(odd);
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(lo, be[j], acc[i * BT + j]);
                acc[i * BT + j] = coopMatMulAdd(hi, bo[j], acc[i * BT + j]);
            }
        }
        stage(1u - b);
        barrier();
    }
#ifdef GLU
    [[unroll]] for (uint i = 0u; i < PAIRS; i++) {
        FAC sg, su;
        // stride 0: every column is the 16 rows' scales
        coopMatLoad(sg, rs.v, r0 + i * 16u, 0u, CM);
        coopMatLoad(su, rs2.v, r0 + i * 16u, 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            FAC st;
            coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
            FAC g = FAC(acc[i * BT + j]) * sg, u = FAC(acc[(PAIRS + i) * BT + j]) * su;
            g = g * st;
            u = u * st;
            HAC o;
            [[unroll]] for (uint e = 0u; e < 8u; e++) { o[e] = glu(float16_t(g[e]), float16_t(u[e])); }
            coopMatStore(o, y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM);
        }
    }
#else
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
            coopMatStore(o, y.v, at, rows, CM);
        }
    }
#endif
}
