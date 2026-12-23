#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// `tern_c3.glsl -DSB` (`matbench tern`, FMT 9) with every load of a pair of
// blocks issued at its start (FMT 10): the weights of all BR tiles as whole
// uvec4 (3 a lane and tile) and the 2-bit word, both blocks' x, the scales
// and block sums. A dispatch that runs alone (a chain of dependent steps)
// waits for one memory latency a pair instead of one a load. -DPF (FMT 11):
// the next pair's weights are loaded while this pair is computed.
//
// Weights, x order and products are FMT 9's: per pair [3][32 lanes] uvec4 of
// five trits a byte, then the lanes' 2-bit words (8 uvec4); A of product m
// pairs with x elements 32 m ..+31 (rows l / 4 and + 8, columns 4 (l % 4) and
// + 16).
// KS > 1 splits the pairs of blocks over KS workgroups (grid y), for
// matrices of few rows: each writes its sums to `part`, and the last of a
// row tile to finish (its counter in `cnt`) adds the KS partial sums in
// order y = 0..KS-1 (the same bits whichever finishes last) and resets the
// counter.
// Grid: x = rows / (16 BR), y = KS.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint BR = 1;
layout(constant_id = 3) const uint KS = 1;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
// scales [K / 256][rows]
layout(set = 0, binding = 1, std430) readonly buffer D { float d[]; };
// int8 activations [8][K]
layout(set = 0, binding = 2, std430) readonly buffer X { uvec4 x[]; };
// block sums of x [K / 256][8]
layout(set = 0, binding = 3, std430) readonly buffer Xs { int xs[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 5, std430) readonly buffer Ts { float ts[]; };
// partial sums [KS][8][rows]
layout(set = 0, binding = 6, std430) coherent buffer Part { float part[]; };
// finished workgroups of each row tile
layout(set = 0, binding = 7, std430) coherent buffer Cnt { uint cnt[]; };
layout(push_constant) uniform Pc { uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB>

const uint NB = K / 256u, NPR = NB / 2u, SG = gl_WorkGroupSize.x / 32u;
shared float red[SG * BR * 128u];
// a subgroup's x of a block [8 positions][16 uvec4]
shared uvec4 xsm[SG * 128u];
shared uint done;

// Element word e (0..31) of block be of a pair: the next trit of its word of
// five (e < 30), else from the 2-bit word c2.
uint word(uint e, uint be, uint c2, inout uint ev[6], inout uint od[6], inout uint hp[6]) {
    if (e >= 30u) { return (c2 >> (2u * (2u * be + e - 30u))) & 0x03030303u; }
    uint k = e / 5u;
    ev[k] *= 3u;
    od[k] *= 3u;
    uint h = ((ev[k] >> 8u) & 0x00FF00FFu) | (od[k] & 0xFF00FF00u);
    uint t = h - 3u * hp[k];
    hp[k] = h;
    return t;
}

void main() {
    uint g = gl_SubgroupID, l = gl_SubgroupInvocationID;
    uint rt0 = gl_WorkGroupID.x * BR;
    uint q0 = gl_WorkGroupID.y * NPR / KS, nq = (gl_WorkGroupID.y + 1u) * NPR / KS - q0;
    uint p0 = q0 + g * nq / SG, p1 = q0 + (g + 1u) * nq / SG;
    // this lane's 64 bytes of a block: position l / 4, from 64 (l % 4)
    uint xb = ((l / 4u) * K + (l % 4u) * 64u) / 16u;
    FAC acc[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i] = FAC(0.0); }
    uvec4 wv[BR][3];
    uint c2v[BR];
#ifdef PF
    if (p0 < p1) {
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uint wb = ((rt0 + i) * NPR + p0) * 104u;
            [[unroll]] for (uint n = 0u; n < 3u; n++) { wv[i][n] = w[wb + n * 32u + l]; }
            c2v[i] = w[wb + 96u + l / 4u][l % 4u];
        }
    }
#endif
    for (uint pr = p0; pr < p1; pr++) {
        uvec4 xv[2][4];
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            [[unroll]] for (uint n = 0u; n < 4u; n++) { xv[be][n] = x[xb + (2u * pr + be) * 16u + n]; }
        }
        uvec4 cw[BR][3];
        uint cc[BR];
#ifdef PF
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            [[unroll]] for (uint n = 0u; n < 3u; n++) { cw[i][n] = wv[i][n]; }
            cc[i] = c2v[i];
        }
        if (pr + 1u < p1) {
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                uint wb = ((rt0 + i) * NPR + pr + 1u) * 104u;
                [[unroll]] for (uint n = 0u; n < 3u; n++) { wv[i][n] = w[wb + n * 32u + l]; }
                c2v[i] = w[wb + 96u + l / 4u][l % 4u];
            }
        }
#else
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uint wb = ((rt0 + i) * NPR + pr) * 104u;
            [[unroll]] for (uint n = 0u; n < 3u; n++) { cw[i][n] = w[wb + n * 32u + l]; }
            cc[i] = w[wb + 96u + l / 4u][l % 4u];
        }
#endif
        IAC xsum[2];
        FAC sc[2][BR];
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            uint b = 2u * pr + be;
            // stride 0: every row is the 8 positions' block sums
            coopMatLoad(xsum[be], xs, b * 8u, 0u, RM);
            [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(sc[be][i], d, b * rows + (rt0 + i) * 16u, 0u, CM); }
        }
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            BM bx[8];
            // the previous block's B loads are done before x is overwritten
            subgroupBarrier();
            [[unroll]] for (uint n = 0u; n < 4u; n++) { xsm[g * 128u + l * 4u + n] = xv[be][n]; }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            [[unroll]] for (uint m = 0u; m < 8u; m++) { coopMatLoad(bx[m], xsm, g * 128u + 2u * m, 16u, CM); }
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                // the block's 6 words of trits (words 6 be ..+5 of the pair),
                // split into their even and odd bytes
                uint ev[6], od[6], hp[6];
                [[unroll]] for (uint kk = 0u; kk < 6u; kk++) {
                    uint k = 6u * be + kk;
                    uint v = cw[i][k / 4u][k % 4u];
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
                acc[i] = acc[i] + FAC(s - xsum[be]) * sc[be][i];
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatStore(acc[i], red, (g * BR + i) * 128u, 16u, CM); }
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < BR * 128u; t += gl_WorkGroupSize.x) {
        uint i = t / 128u, e = t % 128u;
        float v = 0.0;
        [[unroll]] for (uint n = 0u; n < SG; n++) { v += red[(n * BR + i) * 128u + e]; }
        uint p = e / 16u, r = e % 16u;
        if (KS == 1u) {
            y[p * rows + (rt0 + i) * 16u + r] = v * ts[p];
        } else {
            part[(gl_WorkGroupID.y * 8u + p) * rows + (rt0 + i) * 16u + r] = v;
        }
    }
    if (KS > 1u) {
        controlBarrier(gl_ScopeWorkgroup, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared,
                       gl_SemanticsAcquireRelease);
        if (gl_LocalInvocationID.x == 0u) {
            done = atomicAdd(cnt[gl_WorkGroupID.x], 1u, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer,
                             gl_SemanticsAcquireRelease);
        }
        controlBarrier(gl_ScopeWorkgroup, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared,
                       gl_SemanticsAcquireRelease);
        if (done == KS - 1u) {
            for (uint t = gl_LocalInvocationID.x; t < BR * 128u; t += gl_WorkGroupSize.x) {
                uint i = t / 128u, e = t % 128u;
                uint p = e / 16u, r = e % 16u, o = p * rows + (rt0 + i) * 16u + r;
                float v = 0.0;
                for (uint n = 0u; n < KS; n++) { v += part[n * 8u * rows + o]; }
                y[o] = v * ts[p];
            }
            if (gl_LocalInvocationID.x == 0u) { cnt[gl_WorkGroupID.x] = 0u; }
        }
    }
}
