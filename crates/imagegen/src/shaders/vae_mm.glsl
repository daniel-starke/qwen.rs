#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A VAE convolution as one product over gathered taps: `x` [tiles][ih + 2][iw + 2][ci] f16
// (`vae_act.glsl`, with a border) to `y` [tiles][oh][ow][co] f32, weights `w` [co][kp] f16 with
// column k = tap ci + c, bias `b` [co]. Input pixel of output (oy, ox) and tap (dy, dx):
// (oy st + dy - pad, ox st + dx - pad) in the input upsampled 2x nearest when `up`.
// flags & 4: the output clamped to [-1, 1]; flags & 8: `add` [tiles][oh][ow][co] is added.
// `ci` is a multiple of 16 SG, `co` one of 16 SG BR; products are summed in f16 over 16 SG
// channels of a tap, twice as fast as in f32, and those sums in f32.
// The workgroup's SG subgroups (3 or 4) take 16 BR output channels each of the same 16 BT pixels
// and share their taps, which go through shared memory 16 SG channels ahead, a tile of 16
// pixels x 16 channels in one piece (`mul_f.glsl`). Workgroups of the same channels follow each
// other over runs of ZP tiles of pixels. `add` and `y` have pixels up to a multiple of 16.
// Grid: x = ZP, y = co / (16 SG BR), z = pixels of all tiles / (16 BT ZP).
layout(local_size_x_id = 4) in;
layout(constant_id = 0) const uint BR = 3;
layout(constant_id = 1) const uint BT = 4;
layout(constant_id = 2) const uint ZP = 16;
layout(constant_id = 3) const bool HALF = true;
// invocations (always to be given: the workgroup would have one without)
layout(constant_id = 4) const uint NL = 96;
const uint SG = NL / 32u, CS = 16u * SG;
layout(push_constant) uniform Pc {
    U4 x; H1 w; F1 b; F1 add; F1 y;
    uint ci; uint co; uint kp; uint kk; uint st; uint pad; uint up;
    uint ih; uint iw; uint oh; uint ow; uint flags; uint tiles;
};
// 16 bytes of a step's activations, those a lane loads; from one tile to the next (with a gap,
// for the stores' banks), of a step
const uint NX = NL * BT, ML = BT, TS = 34u, NS = BT * SG * TS;
shared uvec4 xs[2u * NS];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// of the 16 bytes i = [16 BT pixels][2 SG] that a lane loads: the output pixel at the first tap,
// its map's first pixel, where in the step's channels, where they go
ivec2 at0[ML];
uint map[ML], part[ML], to[ML];

uvec4 src(uint m, uint tap, uint c) {
    ivec2 q = ((at0[m] + ivec2(tap / kk, tap % kk)) >> int(up)) + 1;
    return x.v[((map[m] + uint(q.x) * (iw + 2u) + uint(q.y)) * ci + c) / 8u + part[m]];
}

void main() {
    uint t0 = (gl_WorkGroupID.z * ZP + gl_WorkGroupID.x) * 16u * BT, one = oh * ow, np = tiles * one;
    if (t0 >= np) { return; }
    uint r0 = (gl_WorkGroupID.y * SG + gl_SubgroupID) * 16u * BR, l = LANE;
    [[unroll]] for (uint m = 0u; m < ML; m++) {
        uint i = l + m * NL, q = i / (2u * SG), p = min(t0 + q, np - 1u);
        map[m] = p / one * (ih + 2u) * (iw + 2u);
        p %= one;
        at0[m] = ivec2(p / ow, p % ow) * int(st) - int(pad);
        part[m] = i % (2u * SG);
        to[m] = ((q / 16u) * SG + part[m] / 2u) * TS + (q & 15u) * 2u + (part[m] & 1u);
    }
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0.0); }
    [[unroll]] for (uint m = 0u; m < ML; m++) { xs[to[m]] = src(m, 0u, 0u); }
    barrier();
    uint now = 0u, taps = kk * kk;
    [[dont_unroll]] for (uint tap = 0u; tap < taps; tap++) {
        [[dont_unroll]] for (uint c = 0u; c < ci; c += CS) {
            bool turn = c + CS == ci;
            uint tn = turn ? min(tap + 1u, taps - 1u) : tap, cn = turn ? 0u : c + CS;
            uvec4 ahead[ML];
            [[unroll]] for (uint m = 0u; m < ML; m++) { ahead[m] = src(m, tn, cn); }
            HAC h[BR * BT];
            [[unroll]] for (uint f = 0u; f < SG; f++) {
                AM a[BR];
                [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(a[i], w.v, (r0 + i * 16u) * kp + tap * ci + c + f * 16u, kp, RM); }
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    BM b;
                    coopMatLoad(b, xs, now + (j * SG + f) * TS, 2u, CM);
                    [[unroll]] for (uint i = 0u; i < BR; i++) {
                        const uint o = i * BT + j;
                        if (HALF) {
                            h[o] = coopMatMulAdd(a[i], b, f == 0u ? HAC(0.0) : h[o]);
                            if (f == SG - 1u) { acc[o] = acc[o] + ACC(h[o]); }
                        } else {
                            acc[o] = coopMatMulAdd(a[i], b, acc[o]);
                        }
                    }
                }
            }
            now = NS - now;
            // (nobody reads that half before the barrier)
            [[unroll]] for (uint m = 0u; m < ML; m++) { xs[now + to[m]] = ahead[m]; }
            barrier();
        }
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint p = t0 + j * 16u;
        if (p >= np) { break; }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uint r = r0 + i * 16u;
            // stride 0: every column is the 16 channels' bias
            ACC o = acc[i * BT + j], v;
            coopMatLoad(v, b.v, r, 0u, CM);
            o = o + v;
            if ((flags & 8u) != 0u) {
                coopMatLoad(v, add.v, p * co + r, co, CM);
                o = o + v;
            }
            if ((flags & 4u) != 0u) {
                [[unroll]] for (uint e = 0u; e < 8u; e++) { o[e] = clamp(o[e], -1.0, 1.0); }
            }
            coopMatStore(o, y.v, p * co + r, co, CM);
        }
    }
}
