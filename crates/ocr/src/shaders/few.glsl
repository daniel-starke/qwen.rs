#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A matrix times the activations of a few positions: y[t][r] = sum_k w[r][k] x[t][k], `w` [rows][K] f16, `x`
// f16. With up to 32 positions such a call waits for the weights, which come from VRAM as fast as enough of
// them are under way at once; with more it is the products that count. A workgroup takes 16 BR rows and 16 BT
// positions, and its subgroups share these rows' elements, PARTS of them, whose sums they add up through
// shared memory. Tiles of 16 x 16 weights and of 16 positions x 16 elements (`tile.glsl`) lie in one piece
// each: they come in whole lines then, faster than 16 pieces of rows.
// Products of 64 elements are summed in f16, twice as fast as in f32, and these sums in f32.
//   ACT 0  `y` [][rows] f16
//   ACT 2  `y` [][rows] f32
//   ACT 3  SwiGLU: a workgroup has 16 BR rows of the gate and as many of the up projection, which are behind
//          `rows` rows of the gate: y = silu(gate) * up, f16, in tiles
// Positions up to the next multiple of 16 BT are read and written. The sums do not depend on BR and BT.
// Grid: x = positions / (16 BT), y = rows / (16 BR): the weights come from the L2 cache for all but the first
// positions.
layout(local_size_x_id = 5) in;
layout(constant_id = 0) const uint K = 1536;
layout(constant_id = 1) const uint PARTS = 3;
layout(constant_id = 2) const uint BR = 1;
layout(constant_id = 3) const uint BT = 1;
layout(constant_id = 4) const uint ACT = 0;
// 32 PARTS
layout(constant_id = 5) const uint NL = 96;
// tiles of a sum in f16, which a subgroup has under way at once
const uint AHEAD = 4u;
layout(push_constant) uniform Pc { H1 w; H1 x; H1 y; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// blocks of 16 rows: of a result, and all
const uint SETS = ACT == 3u ? 2u : 1u, ALL = SETS * BR;
// at most 48 tiles, the card's shared memory
shared float part[ALL * BT * PARTS * 256u];

void main() {
    uint t0 = gl_WorkGroupID.x * 16u * BT, r0 = gl_WorkGroupID.y * 16u * BR;
    ACC acc[ALL * BT];
    [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { acc[o] = ACC(0.0); }
    const uint each = K / PARTS;
    [[dont_unroll]] for (uint k = gl_SubgroupID * each; k < (gl_SubgroupID + 1u) * each; k += 16u * AHEAD) {
        AM a[ALL * AHEAD];
        [[unroll]] for (uint i = 0u; i < ALL; i++) {
            uint r = r0 + i % BR * 16u + i / BR * rows;
            [[unroll]] for (uint f = 0u; f < AHEAD; f++) { coopMatLoad(a[i * AHEAD + f], w.v, r * K + (k + f * 16u) * 16u, 16u, RM); }
        }
        HAC c[ALL * BT];
        [[unroll]] for (uint f = 0u; f < AHEAD; f++) {
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                BM b;
                coopMatLoad(b, x.v, (t0 + j * 16u) * K + (k + f * 16u) * 16u, 16u, CM);
                [[unroll]] for (uint i = 0u; i < ALL; i++) {
                    const uint o = i * BT + j;
                    c[o] = coopMatMulAdd(a[i * AHEAD + f], b, f == 0u ? HAC(0.0) : c[o]);
                }
            }
        }
        [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { acc[o] = acc[o] + ACC(c[o]); }
    }
    [[unroll]] for (uint o = 0u; o < ALL * BT; o++) { coopMatStore(acc[o], part, (o * PARTS + gl_SubgroupID) * 256u, 16u, CM); }
    barrier();
    [[unroll]] for (uint o = 0u; o < BR * BT; o++) {
        if (o % PARTS != gl_SubgroupID) { continue; }
        ACC s[SETS];
        [[unroll]] for (uint g = 0u; g < SETS; g++) {
            s[g] = ACC(0.0);
            [[unroll]] for (uint i = 0u; i < PARTS; i++) {
                ACC v;
                coopMatLoad(v, part, ((g * BR * BT + o) * PARTS + i) * 256u, 16u, CM);
                s[g] = s[g] + v;
            }
        }
        uint t = t0 + o % BT * 16u, r = r0 + o / BT * 16u;
        if (ACT == 3u) {
            HAC u;
            [[unroll]] for (uint e = 0u; e < u.length(); e++) {
                u[e] = float16_t(s[0][e] / (1.0 + exp(-s[0][e])) * s[SETS - 1u][e]);
            }
            coopMatStore(u, y.v, t * rows + r * 16u, 16u, CM);
        } else if (ACT == 2u) {
            coopMatStore(s[0], F1(uvec2(y)).v, t * rows + r, rows, CM);
        } else {
            coopMatStore(HAC(s[0]), y.v, t * rows + r, rows, CM);
        }
    }
}
