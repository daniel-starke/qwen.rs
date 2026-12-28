#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A matrix times the activations of many positions: y[t][r] = b[r] + sum_k w[r][k] x[t][k], `w` [rows][K] f16
// in tiles of 16 x 16 as for `few.glsl`, `x` f16. With HALF products of 64 elements are summed in f16, twice as
// fast as in f32, and these sums in f32.
// The workgroup's four subgroups take 16 BR rows each of the same 16 BT positions and share their
// activations, which go through shared memory a step of 64 elements ahead. There a tile of 16 positions x 16
// elements lies in one piece: the 32 lanes' rows of a tile are then in different banks (with a stride of 128
// bytes all are in one, and a load takes 8x as long).
// Workgroups of the same rows follow each other over runs of ZP tiles of positions, so that the weights come
// from the L2 cache, where the run's activations stay.
//   ACT 0  `y` [][rows] f16
//   ACT 1  the sums are added to `y` f32
//   ACT 2  `y` f32
//   ACT 3  SwiGLU: a subgroup has 8 BR rows of the gate and as many of the up projection, which are behind
//          `rows` rows of the gate: y = silu(gate) * up, f16
//   ACT 4  GLU: the same, but the gate is the second half: y = first * sigmoid(gate)
// Positions up to the next multiple of 16 BT are read and written, of `n`.
// Grid: x = ZP, y = rows of the matrix / (64 BR), z = positions / (16 BT ZP).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint BR = 2;
layout(constant_id = 2) const uint BT = 6;
layout(constant_id = 3) const uint ZP = 16;
layout(constant_id = 4) const uint ACT = 0;
layout(constant_id = 5) const bool HALF = true;
layout(push_constant) uniform Pc { H1 w; F1 b; U4 x; H1 y; uint rows; uint n; };
// those from one tile of a step's activations to the next (with a gap, for the stores' banks), of a step
const uint TS = 34u, NS = BT * 4u * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT positions][8] go, and where they are
#define TO(i) ((((i) >> 7u) * 4u + (((i) & 7u) >> 1u)) * TS + (((i) >> 3u) & 15u) * 2u + ((i) & 1u))
#define SRC(i, k) x.v[((t0 + ((i) >> 3u)) * K + (k)) / 8u + ((i) & 7u)]

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// blocks of 16 rows of the result
const bool GLU = ACT >= 3u;
const uint RES = GLU ? BR / 2u : BR;

void main() {
    uint t0 = (gl_WorkGroupID.z * ZP + gl_WorkGroupID.x) * 16u * BT;
    if (t0 >= n) { return; }
    uint r0 = (gl_WorkGroupID.y * 4u + gl_SubgroupID) * 16u * RES, l = LANE;
    uint row[BR];
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        row[i] = r0 + i % RES * 16u + i / RES * rows;
        // stride 0: every column is the 16 rows' bias
        ACC c;
        coopMatLoad(c, b.v, row[i], 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) { acc[i * BT + j] = c; }
    }
    [[unroll]] for (uint m = 0u; m < BT; m++) { xs[TO(l + m * 128u)] = SRC(l + m * 128u, 0u); }
    barrier();
    [[dont_unroll]] for (uint k = 0u; k < K; k += 64u) {
        uint now = (k & 64u) != 0u ? NS : 0u, next = NS - now, kn = min(k + 64u, K - 64u);
        uvec4 ahead[BT];
        [[unroll]] for (uint m = 0u; m < BT; m++) { ahead[m] = SRC(l + m * 128u, kn); }
        AM a[BR * 4u];
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            [[unroll]] for (uint f = 0u; f < 4u; f++) { coopMatLoad(a[i * 4u + f], w.v, row[i] * K + (k + f * 16u) * 16u, 16u, RM); }
        }
        HAC c[BR * BT];
        [[unroll]] for (uint f = 0u; f < 4u; f++) {
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                BM v;
                coopMatLoad(v, xs, now + (j * 4u + f) * TS, 2u, CM);
                [[unroll]] for (uint i = 0u; i < BR; i++) {
                    const uint o = i * BT + j;
                    if (HALF) {
                        c[o] = coopMatMulAdd(a[i * 4u + f], v, f == 0u ? HAC(0.0) : c[o]);
                    } else {
                        acc[o] = coopMatMulAdd(a[i * 4u + f], v, acc[o]);
                    }
                }
            }
        }
        if (HALF) { [[unroll]] for (uint o = 0u; o < BR * BT; o++) { acc[o] = acc[o] + ACC(c[o]); } }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < BT; m++) { xs[next + TO(l + m * 128u)] = ahead[m]; }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < RES; i++) {
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            ACC s = acc[i * BT + j];
            uint at = (t0 + j * 16u) * rows + r0 + i * 16u;
            if (ACT == 1u) {
                ACC v;
                coopMatLoad(v, F1(uvec2(y)).v, at, rows, CM);
                s = s + v;
            }
            if (ACT == 1u || ACT == 2u) {
                coopMatStore(s, F1(uvec2(y)).v, at, rows, CM);
            } else if (GLU) {
                HAC u;
                [[unroll]] for (uint e = 0u; e < u.length(); e++) {
                    float o = acc[(BR - RES + i) * BT + j][e];
                    u[e] = float16_t(s[e] / (1.0 + exp(ACT == 4u ? -o : -s[e])) * (ACT == 4u ? 1.0 : o));
                }
                coopMatStore(u, y.v, at, rows, CM);
            } else {
                coopMatStore(HAC(s), y.v, at, rows, CM);
            }
        }
    }
}
