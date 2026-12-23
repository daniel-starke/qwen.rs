#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A dense int8 matrix times int8 activations:
//   y[t][r] = rs[r] ts[t] sum_k w[r][k] x[t][k],
// `w` [rows][K] (`dec_i.glsl`), `x` [n][K] and its scales `ts` [n] (`pre.glsl`), `y` f16, with -DF32 f32.
// The card multiplies int8 matrices twice as fast as f16 ones into f16 sums and four times as
// fast as into f32 ones, and the sums are exact.
// The workgroup's four subgroups take 16 BR consecutive rows each of the same 16 BT positions and
// share their activations, which go through shared memory a step of 128 elements ahead. There
// a tile of 16 positions x 32 elements lies in one piece: the 32 lanes' rows of a tile are then
// in different banks (with a stride of 128 bytes all are in one, and a load takes 8x as long).
// Workgroups of the same rows follow each other over runs of ZP tiles of positions, so that the
// weights come from the L2 cache, where the run's activations stay.
// Positions up to the next multiple of 16 BT are read and written, of `n`.
// Grid: x = ZP, y = rows / (64 BR), z = positions / (16 BT ZP).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint BR = 2;
layout(constant_id = 2) const uint BT = 8;
layout(constant_id = 3) const uint ZP = 16;
#ifdef F32
#define Y F1
#define OUT(v) v
#else
#define Y H1
#define OUT(v) HAC(v)
#endif
layout(push_constant) uniform Pc { B1 w; F1 rs; U4 x; F1 ts; Y y; uint rows; uint n; };
// 16 bytes of a step's activations; those from one tile to the next (with a gap, for the
// stores' banks), of a step
const uint NX = 128u * BT, TS = 34u, NS = BT * 4u * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT positions][8] go
#define TO(i) ((((i) >> 7u) * 4u + (((i) & 7u) >> 1u)) * TS + (((i) >> 3u) & 15u) * 2u + ((i) & 1u))

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>

void main() {
    uint t0 = (gl_WorkGroupID.z * ZP + gl_WorkGroupID.x) * 16u * BT;
    if (t0 >= n) { return; }
    uint r0 = (gl_WorkGroupID.y * 4u + gl_SubgroupID) * 16u * BR, l = LANE;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0); }
#define SRC(i, k) x.v[((t0 + ((i) >> 3u)) * K + (k)) / 16u + ((i) & 7u)]
    [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[TO(l + m * 128u)] = SRC(l + m * 128u, 0u); }
    barrier();
    for (uint k = 0u; k < K; k += 128u) {
        uint now = (k & 128u) != 0u ? NS : 0u, next = NS - now, kn = min(k + 128u, K - 128u);
        uvec4 ahead[NX / 128u];
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { ahead[m] = SRC(l + m * 128u, kn); }
        [[unroll]] for (uint f = 0u; f < 4u; f++) {
            AM a[BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(a[i], w.v, (r0 + i * 16u) * K + k + f * 32u, K, RM); }
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                BM b;
                coopMatLoad(b, xs, now + (j * 4u + f) * TS, 2u, CM);
                [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i * BT + j] = coopMatMulAdd(a[i], b, acc[i * BT + j]); }
            }
        }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[next + TO(l + m * 128u)] = ahead[m]; }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        // stride 0: every column is the 16 rows' scales, every row the 16 positions'
        FAC sr;
        coopMatLoad(sr, rs.v, r0 + i * 16u, 0u, CM);
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            FAC st;
            coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
            FAC o = FAC(acc[i * BT + j]) * sr;
            coopMatStore(OUT(o * st), y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM);
        }
    }
}
