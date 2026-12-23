#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A convolution as one product over gathered taps: `x` [h + 2 bd][w + 2 bd][ci] f16 (`snake.glsl`, with
// a border of `bd` pixels) to `y` [h][w][co] f16, weights `m` [co][kh kw ci] f16, bias `b` [co]. The tap
// (dy, dx) of the pixel (py, px) is (py + dy - ph, px + dx - pw). A transposed convolution is one of
// these for each phase of its stride, with weights and offsets of its own.
// `ci` is a multiple of 16 SG, `co` one of 16 SG BR; products are summed in f16 over 16 SG channels
// of a tap, and those sums in f32.
// The workgroup's SG subgroups take 16 BR output channels each of the same 16 BT pixels and share
// their taps, which go through shared memory 16 SG channels ahead, a tile of 16 pixels x 16 channels
// in one piece. Workgroups of the same channels follow each other over runs of ZP tiles of pixels.
// `y` has pixels up to a multiple of 16.
// Grid: x = ZP, y = co / (16 SG BR), z = pixels / (16 BT ZP).
layout(local_size_x_id = 3) in;
layout(constant_id = 0) const uint BR = 2;
layout(constant_id = 1) const uint BT = 8;
layout(constant_id = 2) const uint ZP = 16;
// invocations (always to be given: the workgroup would have one without)
layout(constant_id = 3) const uint NL = 128;
const uint SG = NL / 32u, CS = 16u * SG;
layout(buffer_reference, std430, buffer_reference_align = 2) buffer S1 { float16_t v[]; };
layout(push_constant) uniform Pc {
    U4 x; S1 m; F1 b; S1 y;
    uint h; uint w; uint ci; uint co; uint kh; uint kw; uint ph; uint pw; uint bd;
};
// 16 bytes of a step's activations, those a lane loads; from one tile to the next (with a gap, for
// the stores' banks), of a step
const uint NX = NL * BT, ML = BT, TS = 34u, NS = BT * SG * TS;
shared uvec4 xs[2u * NS];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// of the 16 bytes i = [16 BT pixels][2 SG] that a lane loads: the first tap's pixel in the bordered
// map, where in the step's channels, where they go
uvec2 at0[ML];
uint part[ML], to[ML];

uvec4 src(uint i, uint tap, uint c) {
    uvec2 q = at0[i] + uvec2(tap / kw, tap % kw);
    return x.v[((q.x * (w + 2u * bd) + q.y) * ci + c) / 8u + part[i]];
}

void main() {
    uint t0 = (gl_WorkGroupID.z * ZP + gl_WorkGroupID.x) * 16u * BT, np = h * w;
    if (t0 >= np) { return; }
    uint r0 = (gl_WorkGroupID.y * SG + gl_SubgroupID) * 16u * BR, l = LANE, taps = kh * kw, kp = taps * ci;
    [[unroll]] for (uint i = 0u; i < ML; i++) {
        uint n = l + i * NL, q = n / (2u * SG), p = min(t0 + q, np - 1u);
        at0[i] = uvec2(p / w + bd - ph, p % w + bd - pw);
        part[i] = n % (2u * SG);
        to[i] = ((q / 16u) * SG + part[i] / 2u) * TS + (q & 15u) * 2u + (part[i] & 1u);
    }
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0.0); }
    [[unroll]] for (uint i = 0u; i < ML; i++) { xs[to[i]] = src(i, 0u, 0u); }
    barrier();
    uint now = 0u;
    [[dont_unroll]] for (uint tap = 0u; tap < taps; tap++) {
        [[dont_unroll]] for (uint c = 0u; c < ci; c += CS) {
            bool turn = c + CS == ci;
            uint tn = turn ? min(tap + 1u, taps - 1u) : tap, cn = turn ? 0u : c + CS;
            uvec4 ahead[ML];
            [[unroll]] for (uint i = 0u; i < ML; i++) { ahead[i] = src(i, tn, cn); }
            HAC s[BR * BT];
            [[unroll]] for (uint f = 0u; f < SG; f++) {
                AM a[BR];
                [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(a[i], m.v, (r0 + i * 16u) * kp + tap * ci + c + f * 16u, kp, RM); }
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    BM t;
                    coopMatLoad(t, xs, now + (j * SG + f) * TS, 2u, CM);
                    [[unroll]] for (uint i = 0u; i < BR; i++) {
                        const uint o = i * BT + j;
                        s[o] = coopMatMulAdd(a[i], t, f == 0u ? HAC(0.0) : s[o]);
                        if (f == SG - 1u) { acc[o] = acc[o] + ACC(s[o]); }
                    }
                }
            }
            now = NS - now;
            // (nobody reads that half before the barrier)
            [[unroll]] for (uint i = 0u; i < ML; i++) { xs[now + to[i]] = ahead[i]; }
            barrier();
        }
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint p = t0 + j * 16u;
        if (p >= np) { break; }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            uint r = r0 + i * 16u;
            // stride 0: every column is the 16 channels' bias
            ACC v;
            coopMatLoad(v, b.v, r, 0u, CM);
            coopMatStore(HAC(acc[i * BT + j] + v), y.v, p * co + r, co, CM);
        }
    }
}
