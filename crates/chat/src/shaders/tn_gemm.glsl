#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "tn_code.glsl"
// `tn_gemv.glsl`'s products for a piece: a subgroup computes 16 BR rows x 16 BT positions over all
// columns, block after block, so a position's result does not depend on the piece it is in. The
// workgroup's subgroups share the activations, which go through shared memory a block of 256 columns
// a step, loaded while the block before computes. The weights of a product are decoded right before
// it: the registers do not hold those of a block beside the sums. Positions up to the next multiple of 16 BT are
// written.
// Grid: x = rows / (16 BR SG), y = positions / (16 BT).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint BR = 4;
layout(constant_id = 3) const uint BT = 2;
layout(constant_id = 4) const bool HALF = false;
// row length of `xs`
layout(constant_id = 5) const uint XS = 1152;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I1 { int v[]; };
layout(push_constant) uniform Pc { U4 w; H1 d; U4 x; I1 xs; F1 ts; F1 y; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>

const uint NPR = K / 512u, NL = gl_WorkGroupSize.x, SG = NL / 32u;
// uvec4 of a step's activations, [16 BT positions][16], and a lane's
const uint NX = 256u * BT, LX = (NX + NL - 1u) / NL;
// A tile of 16 positions x 32 columns lies in one piece: the lanes that load it are in each other's
// way where its rows lie apart. uvec4 from one tile to the next (with a gap, for the stores'
// banks), of a step
const uint TS = 34u, NS = 8u * BT * TS;
shared uvec4 xsm[2u * NS];
// where uvec4 i = [16 BT positions][16] goes
#define TO(i) ((((i) >> 8u) * 8u + (((i) & 15u) >> 1u)) * TS + (((i) >> 4u) & 15u) * 2u + ((i) & 1u))
// the product before which the next block goes there
const uint AT = 5u;

void main() {
    uint l = gl_SubgroupInvocationID, me = LANE;
    uint rt0 = (gl_WorkGroupID.x * SG + gl_SubgroupID) * BR, t0 = gl_WorkGroupID.y * 16u * BT;
    FAC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = FAC(0.0); }
    [[unroll]] for (uint m = 0u; m < LX; m++) {
        uint i = me + m * NL;
        if (i < NX) { xsm[TO(i)] = x.v[(t0 + i / 16u) * (K / 16u) + i % 16u]; }
    }
    barrier();
    for (uint pr = 0u; pr < NPR; pr++) {
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            uint b = 2u * pr + be, next = min(b + 1u, 2u * NPR - 1u);
            uvec4 ahead[LX];
            [[unroll]] for (uint m = 0u; m < LX; m++) {
                uint i = me + m * NL;
                if (i < NX) { ahead[m] = x.v[(t0 + i / 16u) * (K / 16u) + next * 16u + i % 16u]; }
            }
            // the block's six words of five trits a byte, and the lane's word of two bits
            uint cw[BR][6], cc[BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                uint wb = ((rt0 + i) * NPR + pr) * PAIR;
                uvec4 whole = w.v[wb + be * 64u + l];
                uvec2 part = V2U(uvec2(w)).v[(wb + 32u + l) * 2u + be];
                cw[i] = be == 0u ? uint[](whole.x, whole.y, whole.z, whole.w, part.x, part.y) : uint[](part.x, part.y, whole.x, whole.y, whole.z, whole.w);
                cc[i] = w.v[wb + 96u + l / 4u][l % 4u];
            }
            IAC s[BR * BT];
            [[unroll]] for (uint i = 0u; i < BR * BT; i++) { s[i] = IAC(0); }
            uint ev[BR][6], od[BR][6], hp[BR][6];
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                [[unroll]] for (uint k = 0u; k < 6u; k++) {
                    ev[i][k] = cw[i][k] & 0x00FF00FFu;
                    od[i][k] = (cw[i][k] >> 8u) & 0x00FF00FFu;
                    hp[i][k] = 0u;
                }
            }
            [[unroll]] for (uint m = 0u; m < 8u; m++) {
                // (the registers that hold the next block are free again soon)
                if (m == AT) {
                    [[unroll]] for (uint n = 0u; n < LX; n++) {
                        uint i = me + n * NL;
                        if (i < NX) { xsm[(1u - be) * NS + TO(i)] = ahead[n]; }
                    }
                }
                AM a[BR];
                [[unroll]] for (uint i = 0u; i < BR; i++) {
                    [[unroll]] for (uint wd = 0u; wd < 4u; wd++) {
                        uint t = word(4u * m + wd, be, cc[i], ev[i], od[i], hp[i]);
                        [[unroll]] for (uint by = 0u; by < 4u; by++) { a[i][4u * wd + by] = uint8_t(t >> (8u * by)); }
                    }
                }
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    BM bx;
                    coopMatLoad(bx, xsm, be * NS + (j * 8u + m) * TS, 2u, CM);
                    [[unroll]] for (uint i = 0u; i < BR; i++) { s[i * BT + j] = coopMatMulAdd(a[i], bx, s[i * BT + j]); }
                }
            }
            FAC sc[BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                HAC h;
                coopMatLoad(h, d.v, b * rows + (rt0 + i) * 16u, 0u, CM);
                sc[i] = FAC(h);
            }
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                IAC xsum;
                // stride 0: every row is the 16 positions' block sums
                coopMatLoad(xsum, xs.v, b * XS + t0 + j * 16u, 0u, RM);
                [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i * BT + j] = acc[i * BT + j] + FAC(s[i * BT + j] - xsum) * sc[i]; }
            }
            barrier();
        }
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        FAC st;
        coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            FAC o = acc[i * BT + j] * st;
            uint at = (t0 + j * 16u) * rows + (rt0 + i) * 16u;
            if (HALF) { coopMatStore(HAC(o), H1(uvec2(y)).v, at, rows, CM); } else { coopMatStore(o, y.v, at, rows, CM); }
        }
    }
}
