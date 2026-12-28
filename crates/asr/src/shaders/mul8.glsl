#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// The encoder's products: an int8 matrix times int8 activations,
//   s[t][r] = b[r] + rs[r] ts[t] sum_k w[r][k] x[t][k],
// `w` [][K] in tiles of 16 rows x 32 elements, each in one piece, with a scale `rs` a row, `x` [n][K] with a scale
// `ts` a row. The sums are exact, and the card multiplies int8 twice as fast as f16.
// (The matrices are loaded from words: from bytes the driver takes every word apart and puts it together again.)
// The workgroup's four subgroups take 16 BR rows each of the same 16 BT positions and share their activations,
// which go through shared memory a step of 128 elements ahead. There a tile of 16 positions x 32 elements lies in
// one piece: the 32 lanes' rows of a tile are then in different banks.
// Workgroups of the same rows follow each other over runs of ZP tiles of positions, so that the weights come from
// the L2 cache, where the run's activations stay.
//   ACT 0  `y` [][rows] f16
//   ACT 1  the same, and `y` as it was is added
//   ACT 3  SwiGLU: a subgroup has 8 BR rows of the gate and as many of the up projection, which are behind `rows`
//          rows of the gate: y = silu(gate) * up, f16
//   ACT 4  GLU: the same, but the gate is the second half: y = first * sigmoid(gate)
// Positions up to the next multiple of 16 BT are read and written, of `n`.
// Grid: x = ZP, y = rows of the matrix / (64 BR), z = positions / (16 BT ZP).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 1280;
layout(constant_id = 1) const uint BR = 2;
layout(constant_id = 2) const uint BT = 8;
layout(constant_id = 3) const uint ZP = 16;
layout(constant_id = 4) const uint ACT = 0;
layout(push_constant) uniform Pc { U4 w; F1 rs; F1 b; U4 x; F1 ts; H1 y; uint rows; uint n; };
// those from one tile of a step's activations to the next (with a gap, for the stores' banks), of a step
const uint TS = 34u, NS = BT * 4u * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT positions][8] go, and where they are
#define TO(i) ((((i) >> 7u) * 4u + (((i) & 7u) >> 1u)) * TS + (((i) >> 3u) & 15u) * 2u + ((i) & 1u))
#define SRC(i, k) x.v[((t0 + ((i) >> 3u)) * K + (k)) / 16u + ((i) & 7u)]

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>

// blocks of 16 rows of the result
const bool GLU = ACT >= 3u;
const uint RES = GLU ? BR / 2u : BR;

void main() {
    uint t0 = (gl_WorkGroupID.z * ZP + gl_WorkGroupID.x) * 16u * BT;
    if (t0 >= n) { return; }
    uint r0 = (gl_WorkGroupID.y * 4u + gl_SubgroupID) * 16u * RES, l = LANE;
    uint row[BR];
    IAC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR; i++) { row[i] = r0 + i % RES * 16u + i / RES * rows; }
    [[unroll]] for (uint o = 0u; o < BR * BT; o++) { acc[o] = IAC(0); }
    [[unroll]] for (uint m = 0u; m < BT; m++) { xs[TO(l + m * 128u)] = SRC(l + m * 128u, 0u); }
    barrier();
    [[dont_unroll]] for (uint k = 0u; k < K; k += 128u) {
        uint now = (k & 128u) != 0u ? NS : 0u, next = NS - now, kn = min(k + 128u, K - 128u);
        uvec4 ahead[BT];
        [[unroll]] for (uint m = 0u; m < BT; m++) { ahead[m] = SRC(l + m * 128u, kn); }
        [[unroll]] for (uint f = 0u; f < 4u; f++) {
            AM a[BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(a[i], w.v, row[i] * (K / 16u) + k + f * 32u, 2u, RM); }
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                BM v;
                coopMatLoad(v, xs, now + (j * 4u + f) * TS, 2u, CM);
                [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i * BT + j] = coopMatMulAdd(a[i], v, acc[i * BT + j]); }
            }
        }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < BT; m++) { xs[next + TO(l + m * 128u)] = ahead[m]; }
        barrier();
    }
    // stride 0: every column is the 16 rows' scales or bias, every row the 16 positions' scales
    ACC sr[BR], br[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        coopMatLoad(sr[i], rs.v, row[i], 0u, CM);
        coopMatLoad(br[i], b.v, row[i], 0u, CM);
    }
    // (all under way before the first store, else each waits for the one before)
    HAC was[RES * BT];
    if (ACT == 1u) {
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            [[unroll]] for (uint i = 0u; i < RES; i++) { coopMatLoad(was[i * BT + j], y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM); }
        }
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        ACC st;
        coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
        [[unroll]] for (uint i = 0u; i < RES; i++) {
            ACC s = ACC(acc[i * BT + j]) * sr[i] * st + br[i];
            uint at = (t0 + j * 16u) * rows + r0 + i * 16u;
            if (ACT == 1u) {
                coopMatStore(HAC(s + ACC(was[i * BT + j])), y.v, at, rows, CM);
            } else if (GLU) {
                const uint o = BR - RES + i;
                ACC q = ACC(acc[o * BT + j]) * sr[o] * st + br[o];
                HAC u;
                [[unroll]] for (uint e = 0u; e < u.length(); e++) {
                    u[e] = float16_t(s[e] / (1.0 + exp(ACT == 4u ? -q[e] : -s[e])) * (ACT == 4u ? 1.0 : q[e]));
                }
                coopMatStore(u, y.v, at, rows, CM);
            } else {
                coopMatStore(HAC(s), y.v, at, rows, CM);
            }
        }
    }
}
