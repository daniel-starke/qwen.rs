#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "tn_code.glsl"
// A ternary matrix (`tn_code.glsl`) times the int8 activations of up to NP positions, 8 or 16:
//   y[p][r] = ts[p] sum_b d[b][r] sum_k (code[r][k] - 1) x[p][k], b the blocks of 256 columns.
// All NP columns are always computed (as many rows of `y` are written), so a position's result
// is the same bit by bit in a call of any size. The subgroups split the pairs of blocks evenly, and
// their sums are added in a fixed order.
// All loads of a pair are issued at its start, so a dispatch that runs alone waits once a pair.
// Grid: x = rows / (16 BR).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint BR = 2;
layout(constant_id = 3) const bool HALF = false;
// row length of `xs`
layout(constant_id = 4) const uint XS = 1152;
layout(constant_id = 5) const uint NP = 8;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I1 { int v[]; };
layout(push_constant) uniform Pc { U4 w; H1 d; U4 x; I1 xs; F1 ts; F1 y; uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, NP, gl_MatrixUseB>

// (NS1: sums of 16 rows; a lane has HP x 64 bytes of a block's activations)
const uint NPR = K / 512u, SG = gl_WorkGroupSize.x / 32u, NS1 = 16u * NP, HP = NP / 8u;
shared float red[SG * BR * NS1];
// A subgroup's activations of a block, 8 tiles of NP positions x 32 columns. Each lies in one piece:
// the lanes that load it are in each other's way where its rows lie apart. uvec4 from one tile to
// the next (with a gap, for the stores' banks), of a block
const uint TS = 2u * NP + 2u, NS = 8u * TS;
shared uvec4 xsm[SG * NS];

void main() {
    uint g = gl_SubgroupID, l = gl_SubgroupInvocationID, rt0 = gl_WorkGroupID.x * BR;
    uint p0 = g * NPR / SG, p1 = (g + 1u) * NPR / SG;
    // this lane's 64 bytes of a block: position l / 4 (and l / 4 + 8), from 64 (l % 4)
    uint xb = ((l / 4u) * K + (l % 4u) * 64u) / 16u;
    FAC acc[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i] = FAC(0.0); }
    for (uint pr = p0; pr < p1; pr++) {
        uvec4 xv[2][4u * HP], cw[BR][3];
        uint cc[BR];
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            [[unroll]] for (uint n = 0u; n < 4u * HP; n++) { xv[be][n] = x.v[xb + n / 4u * (K / 2u) + (2u * pr + be) * 16u + n % 4u]; }
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uint wb = ((rt0 + i) * NPR + pr) * PAIR;
            [[unroll]] for (uint n = 0u; n < 3u; n++) { cw[i][n] = w.v[wb + n * 32u + l]; }
            cc[i] = w.v[wb + 96u + l / 4u][l % 4u];
        }
        IAC xsum[2];
        HAC sc[2][BR];
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            uint b = 2u * pr + be;
            // stride 0: every row is the positions' block sums, every column the rows' scales
            coopMatLoad(xsum[be], xs.v, b * XS, 0u, RM);
            [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(sc[be][i], d.v, b * rows + (rt0 + i) * 16u, 0u, CM); }
        }
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            BM bx[8];
            // the block before is read before it is overwritten
            subgroupBarrier();
            [[unroll]] for (uint n = 0u; n < 4u * HP; n++) { xsm[g * NS + (l % 4u * 2u + n % 4u / 2u) * TS + (l / 4u + n / 4u * 8u) * 2u + n % 2u] = xv[be][n]; }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            [[unroll]] for (uint m = 0u; m < 8u; m++) { coopMatLoad(bx[m], xsm, g * NS + m * TS, 2u, CM); }
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                uint ev[6], od[6], hp[6];
                [[unroll]] for (uint kk = 0u; kk < 6u; kk++) {
                    uint k = 6u * be + kk, v = cw[i][k / 4u][k % 4u];
                    ev[kk] = v & 0x00FF00FFu;
                    od[kk] = (v >> 8u) & 0x00FF00FFu;
                    hp[kk] = 0u;
                }
                IAC s = IAC(0);
                [[unroll]] for (uint m = 0u; m < 8u; m++) {
                    AM a;
                    [[unroll]] for (uint wd = 0u; wd < 4u; wd++) {
                        uint t = word(4u * m + wd, be, cc[i], ev, od, hp);
                        [[unroll]] for (uint by = 0u; by < 4u; by++) { a[4u * wd + by] = uint8_t(t >> (8u * by)); }
                    }
                    s = coopMatMulAdd(a, bx[m], s);
                }
                acc[i] = acc[i] + FAC(s - xsum[be]) * FAC(sc[be][i]);
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatStore(acc[i], red, (g * BR + i) * NS1, 16u, CM); }
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < BR * NS1; t += gl_WorkGroupSize.x) {
        uint i = t / NS1, e = t % NS1, p = e / 16u;
        float v = 0.0;
        [[unroll]] for (uint n = 0u; n < SG; n++) { v += red[(n * BR + i) * NS1 + e]; }
        uint at = p * rows + (rt0 + i) * 16u + e % 16u;
        v *= ts.v[p];
        if (HALF) { H1(uvec2(y)).v[at] = float16_t(v); } else { y.v[at] = v; }
    }
}
