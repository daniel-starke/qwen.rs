#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
// The decoder's products, an int8 matrix times int8 activations of a few positions:
//   y[t][r] = rs[r] sum_g ts[g][t] sum_(k in g) w[r][k] x[t][k],
// `w` [][K] in tiles of 16 rows x 32 elements with a scale `rs` a row, `x` in tiles of 16 positions x 32 elements, each in
// one piece (`tile8.glsl`), with a scale `ts` [K / G][CALL] for each G elements. A block's sums are exact, those over
// the blocks f32 in a fixed order.
// Such a call waits for the weights, which come from VRAM as fast as enough of them are under way at once. A
// workgroup takes 16 BR rows and 16 BT positions, and its PARTS subgroups share these rows' elements, whose sums they
// add up through shared memory: a subgroup has AHEAD tiles of a row block under way, most often all of its own.
//   ACT 0  `y` [][rows] f16
//   ACT 2  `y` [][rows] f32
//   ACT 3  SwiGLU: a workgroup has 16 BR rows of the gate and as many of the up projection, which are behind `rows` rows
//          of the gate: silu(gate) * up, as activations with a scale for each 32 elements, `ys`; for BR = 2
// Positions up to the next multiple of 16 BT are read and written. Nothing depends on BR and BT.
// Grid: x = positions / (16 BT), y = rows / (16 BR).
layout(local_size_x_id = 7) in;
layout(constant_id = 0) const uint K = 1024;
layout(constant_id = 1) const uint PARTS = 4;
layout(constant_id = 2) const uint BR = 1;
layout(constant_id = 3) const uint BT = 1;
layout(constant_id = 4) const uint ACT = 0;
layout(constant_id = 5) const uint G = 128;
layout(constant_id = 6) const uint AHEAD = 8;
// 32 PARTS
layout(constant_id = 7) const uint NL = 128;
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; H1 y; F1 ys; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>

// blocks of 16 rows: of a result, and all; tiles of a block that has a scale
const uint SETS = ACT == 3u ? 2u : 1u, ALL = SETS * BR, GT = G / 32u;
// at most 48 tiles, the card's shared memory
shared float part[ALL * BT * PARTS * 256u];

void main() {
    uint t0 = gl_WorkGroupID.x * 16u * BT, r0 = gl_WorkGroupID.y * 16u * BR;
    uint row[ALL];
    ACC acc[ALL * BT];
    [[unroll]] for (uint i = 0u; i < ALL; i++) { row[i] = r0 + i % BR * 16u + i / BR * rows; }
    [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { acc[o] = ACC(0.0); }
    const uint each = K / PARTS;
    [[dont_unroll]] for (uint k = gl_SubgroupID * each; k < (gl_SubgroupID + 1u) * each; k += 32u * AHEAD) {
        AM a[ALL * AHEAD];
        [[unroll]] for (uint i = 0u; i < ALL; i++) {
            [[unroll]] for (uint f = 0u; f < AHEAD; f++) { coopMatLoad(a[i * AHEAD + f], w.v, row[i] * (K / 16u) + k + f * 32u, 2u, RM); }
        }
        [[unroll]] for (uint g = 0u; g < AHEAD / GT; g++) {
            IAC c[ALL * BT];
            [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { c[o] = IAC(0); }
            [[unroll]] for (uint f = 0u; f < GT; f++) {
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    BM b;
                    coopMatLoad(b, x.v, (t0 + j * 16u) * (K / 16u) + k + (g * GT + f) * 32u, 2u, CM);
                    [[unroll]] for (uint i = 0u; i < ALL; i++) { c[i * BT + j] = coopMatMulAdd(a[i * AHEAD + g * GT + f], b, c[i * BT + j]); }
                }
            }
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                // stride 0: every row is the 16 positions' scales
                ACC st;
                coopMatLoad(st, ts.v, (k / G + g) * CALL + t0 + j * 16u, 0u, RM);
                // (fused by name: else the compiler fuses them or not, by BT, and a row's bits hang on the size of its call)
                [[unroll]] for (uint i = 0u; i < ALL; i++) {
                    const uint o = i * BT + j;
                    [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[o][e] = fma(float(c[o][e]), st[e], acc[o][e]); }
                }
            }
        }
    }
    [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { coopMatStore(acc[o], part, (o * PARTS + gl_SubgroupID) * 256u, 16u, CM); }
    barrier();
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        // (f32: the driver rounds what is f16 in between or not, by BT)
        float u[BR][8];
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            // (a subgroup has a tile, or the tiles of the same positions if these share a scale)
            if ((ACT == 3u ? j : i * BT + j) % PARTS != gl_SubgroupID) { continue; }
            ACC s[SETS];
            [[unroll]] for (uint q = 0u; q < SETS; q++) {
                s[q] = ACC(0.0);
                [[unroll]] for (uint p = 0u; p < PARTS; p++) {
                    ACC v;
                    coopMatLoad(v, part, (((q * BR + i) * BT + j) * PARTS + p) * 256u, 16u, CM);
                    s[q] = s[q] + v;
                }
                ACC sr;
                coopMatLoad(sr, rs.v, row[q * BR + i], 0u, CM);
                s[q] = s[q] * sr;
            }
            uint t = t0 + j * 16u, r = r0 + i * 16u;
            if (ACT == 3u) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) { u[i][e] = s[0][e] / (1.0 + exp(-s[0][e])) * s[SETS - 1u][e]; }
            } else if (ACT == 2u) {
                coopMatStore(s[0], F1(uvec2(y)).v, t * rows + r, rows, CM);
            } else {
                coopMatStore(HAC(s[0]), y.v, t * rows + r, rows, CM);
            }
        }
        if (ACT == 3u && j % PARTS == gl_SubgroupID) {
            // of a tile a lane has rows m and m + 8 and four columns, elements e of the positions `at`
            uint l = gl_SubgroupInvocationID, m = l >> 2u, t = t0 + j * 16u;
            uvec4 at = (l & 3u) * 2u + uvec4(0u, 1u, 8u, 9u);
            vec4 top = vec4(1e-30);
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) { top[e & 3u] = max(top[e & 3u], abs(u[i][e])); }
            }
            [[unroll]] for (uint d = 4u; d < 32u; d *= 2u) { top = max(top, subgroupShuffleXor(top, d)); }
            B1 o = B1(uvec2(y));
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                    o.v[t * rows + r0 * 16u + at[e & 3u] * 32u + i * 16u + m + (e >> 2u) * 8u] = int8_t(round(u[i][e] * (127.0 / top[e & 3u])));
                }
            }
            if (m == 0u) {
                [[unroll]] for (uint e = 0u; e < 4u; e++) { ys.v[r0 / 32u * CALL + t + at[e]] = top[e] / 127.0; }
            }
        }
    }
}
