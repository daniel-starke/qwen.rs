#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/dims.glsl"
// The gated delta-net's recurrence over a whole sequence of n positions, from a state of zeros, with the
// blocks `m` of `delta_block.glsl`, one after the other. A subgroup has 16 of a head's 128 columns, which
// only mix with themselves. The state is f32, what is multiplied with it f16.
//   o [n][HV][128]
// Grid: x = 8 HV.
layout(local_size_x = 32) in;
layout(constant_id = 0) const bool BACK = false;
#include "delta.glsl"
layout(push_constant) uniform Pc { H1 m; V4 o; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// the state by columns [16][128], the block's d by columns [16][16], its results [16][16]
shared float16_t st[2048];
shared float16_t dt[256];
shared vec4 y[64];

// What a block's d and results are made of, at `at`.
void load(uint at, uint c, out AM w[8], out AM x[8], out AM v, out AM z, out BM p) {
    [[unroll]] for (uint r = 0u; r < 8u; r++) {
        coopMatLoad(w[r], m.v, at + AT_W + r * 16u, 128u, RM);
        coopMatLoad(x[r], m.v, at + AT_X + r * 16u, 128u, RM);
    }
    coopMatLoad(v, m.v, at + AT_N, 16u, RM);
    coopMatLoad(z, m.v, at + AT_Y, 16u, RM);
    coopMatLoad(p, m.v, at + AT_V + c * 16u, 16u, CM);
}

void main() {
    uint l = gl_SubgroupInvocationID, h = gl_WorkGroupID.x / 8u, c = gl_WorkGroupID.x % 8u * 16u;
    ACC s[8];
    [[unroll]] for (uint r = 0u; r < 8u; r++) { s[r] = ACC(0.0); }
    [[unroll]] for (uint e = 0u; e < 64u; e++) { st[e * 32u + l] = float16_t(0.0); }
    barrier();
    AM w[8], x[8], v, z;
    BM p;
    load(h * BLOCK, c, w, x, v, z, p);
    const uint blocks = (n + 15u) / 16u;
    for (uint b = 0u; b < blocks; b++) {
        uint at = (b * HV + h) * BLOCK;
        AM u[8];
        [[unroll]] for (uint r = 0u; r < 8u; r++) { coopMatLoad(u[r], m.v, at + AT_U + r * 256u, 16u, RM); }
        float g = F1(uvec2(m)).v[(at + AT_G) / 2u];
        ACC d = coopMatMulAdd(v, p, ACC(0.0)), a = coopMatMulAdd(z, p, ACC(0.0));
        [[unroll]] for (uint r = 0u; r < 8u; r++) {
            BM q;
            coopMatLoad(q, st, r * 16u, 128u, CM);
            d = coopMatMulAdd(w[r], q, d);
            a = coopMatMulAdd(x[r], q, a);
        }
        coopMatStore(HAC(d), dt, 0u, 16u, CM);
        coopMatStore(a, y, 0u, 4u, RM);
        // (the next block's come while the state changes)
        load(min(at + HV * BLOCK, ((blocks - 1u) * HV + h) * BLOCK), c, w, x, v, z, p);
        barrier();
        BM q;
        coopMatLoad(q, dt, 0u, 16u, CM);
        [[unroll]] for (uint r = 0u; r < 8u; r++) {
            s[r] = coopMatMulAdd(u[r], q, s[r] * g);
            coopMatStore(HAC(s[r]), st, r * 16u, 128u, CM);
        }
        [[unroll]] for (uint e = 0u; e < 2u; e++) {
            uint j = e * 32u + l, t = b * 16u + j / 4u;
            if (t < n) { o.v[((BACK ? n - 1u - t : t) * HV + h) * 32u + c / 4u + j % 4u] = y[j]; }
        }
        barrier();
    }
}
