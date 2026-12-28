#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "trellis.glsl"
// `pl_gemm.glsl`'s products for a call of up to NP = 8 HP positions, bit by bit the same. So few that
// loading the weights from VRAM takes longer than all else: every subgroup is a workgroup of its own, takes 16
// rows and has the weights of AHEAD steps on their way while it computes as many. Its shared memory only turns
// words into matrices.
// All NP positions are read and written.
// Grid: x = rows / 16.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint K = 5120;
layout(constant_id = 1) const uint HP = 2;
// the results are f16, else f32
layout(constant_id = 2) const bool HALF = false;
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };
// (with a gap, for the stores' banks)
const uint TS = 34u;
#include "pl_code.glsl"
const uint NP = 8u * HP;
// (K is a multiple of 64 of them)
const uint AHEAD = 8u;
shared uvec4 xs[2u * TS];
shared uvec4 ws[2u * TS];

#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, NP, gl_MatrixUseAccumulator>
#define BM coopmat<int8_t, gl_ScopeSubgroup, KS, NP, gl_MatrixUseB>

// (written out: with `place` the driver makes a slower kernel of it for two rows a chain)
// The codes of step s of row r. Behind the last step is what follows its codes in their chains: the first
// ones of the chain's next row, or themselves at its end.
uvec4 code(uint r, uint s, uint h) {
    if (s >= STEPS) {
        bool on = SPAN > 1u && (r / 16u + 1u) % SPAN != 0u;
        r += on ? 16u : 0u;
        s = on ? 0u : STEPS - 1u;
    }
    return w.v[r * (K / 32u) + s * 2u + h];
}

void main() {
    uint me = gl_SubgroupInvocationID, r0 = gl_WorkGroupID.x * 16u, r = r0 + (me >> 1u), h = me & 1u;
    ACC acc = ACC(0);
    uvec4 now = code(r, 0u, h), w1[AHEAD], x1[AHEAD * HP];
    [[unroll]] for (uint u = 0u; u < AHEAD; u++) {
        w1[u] = code(r, u + 1u, h);
        [[unroll]] for (uint m = 0u; m < HP; m++) { x1[u * HP + m] = part(0u, u, me + m * 32u); }
    }
    for (uint s = 0u; s < STEPS; s += AHEAD) {
        uvec4 w0[AHEAD], x0[AHEAD * HP];
        [[unroll]] for (uint u = 0u; u < AHEAD; u++) { w0[u] = w1[u]; }
        [[unroll]] for (uint u = 0u; u < AHEAD * HP; u++) { x0[u] = x1[u]; }
        if (s + AHEAD < STEPS) {
            [[unroll]] for (uint u = 0u; u < AHEAD; u++) {
                w1[u] = code(r, s + AHEAD + u + 1u, h);
                [[unroll]] for (uint m = 0u; m < HP; m++) { x1[u * HP + m] = part(0u, s + AHEAD + u, me + m * 32u); }
            }
        }
        [[unroll]] for (uint u = 0u; u < AHEAD; u++) {
            uvec4 even, odd;
            levels(now, w0[u], even, odd);
            now = w0[u];
            ws[me] = even;
            ws[TS + me] = odd;
            [[unroll]] for (uint m = 0u; m < HP; m++) { xs[to(me + m * 32u)] = x0[u * HP + m]; }
            barrier();
            AM lo, hi;
            coopMatLoad(lo, ws, 0u, 2u, RM);
            coopMatLoad(hi, ws, TS, 2u, RM);
            BM be, bo;
            coopMatLoad(be, xs, 0u, 2u, CM);
            coopMatLoad(bo, xs, TS, 2u, CM);
            acc = coopMatMulAdd(lo, be, acc);
            acc = coopMatMulAdd(hi, bo, acc);
            barrier();
        }
    }
    FAC sr, st;
    // stride 0: every column is the 16 rows' scales
    coopMatLoad(sr, rs.v, r0, 0u, CM);
    coopMatLoad(st, ts.v, 0u, 0u, RM);
    FAC o = FAC(acc) * sr;
    o = o * st;
    if (HALF) { coopMatStore(HAC(o), H1(uvec2(y)).v, r0, rows, CM); } else { coopMatStore(o, y.v, r0, rows, CM); }
}
