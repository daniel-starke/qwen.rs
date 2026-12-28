#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_shuffle : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
#include "recur_m.glsl"
// What `recur_big.glsl` needs of a block of 16 positions besides its keys, queries and values: with c(i, t) the
// product of the g behind position i up to t, all(t) that of all up to t,
//   L(t, i) = beta(t) c(i, t) k(t) . k(i) for i < t,  N = (1 + L)^-1 beta,  T(t, i) = c(i, t) q(t) . k(i) for i <= t
// It depends on no state, so all blocks are made at once. The value heads of a key head have its products in common.
//   x [n][32 + HV][128] f16 (`conv.glsl`), bg [n][HV] (beta, g). Positions behind the end change nothing.
// With WHOLE there is BACK: time goes from the last position to the first, also in a block, whose matrices stay in the
// order of the positions.
// Grid: x = 16 key heads, y = blocks.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { U4 x; V2 bg; H1 m; uint n; };

#ifdef WHOLE
layout(constant_id = 0) const bool BACK = false;
// the position in a block at time t, and the other way round
#define AT(t) (BACK ? 15u - (t) : (t))
#else
#define AT(t) (t)
#endif

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

const uint VH = HV / 16u;
// keys, then queries, in tiles of 16 positions x 16 elements; the subgroups' parts of the products
shared uvec4 kq[2u * 8u * 32u];
shared float part[4u * 512u];

void main() {
    uint kh = gl_WorkGroupID.x, b = gl_WorkGroupID.y * 16u, i = LANE, s = gl_SubgroupID;
    uvec4 a[4];
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        // (16 bytes of a row: 8 of its elements)
        uint j = i + e * 128u, p = b + AT(j % 256u / 16u);
        a[e] = p < n ? x.v[(p * (32u + HV) + kh + (j < 256u ? 16u : 0u)) * 16u + j % 16u] : uvec4(0u);
    }
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = i + e * 128u;
        kq[j / 256u * 256u + j % 16u / 2u * 32u + j % 256u / 16u * 2u + j % 2u] = a[e];
    }
    vec2 r[VH];
    [[unroll]] for (uint h = 0u; h < VH; h++) { r[h] = b + AT(i % 16u) < n ? bg.v[(b + AT(i % 16u)) * HV + kh * VH + h] : vec2(0.0, 1.0); }
    barrier();
    ACC y = ACC(0.0), z = ACC(0.0);
    [[unroll]] for (uint u = 0u; u < 2u; u++) {
        AM k, q;
        BM t;
        uint d = (s * 2u + u) * 32u;
        coopMatLoad(k, kq, d, 2u, RM);
        coopMatLoad(q, kq, 256u + d, 2u, RM);
        coopMatLoad(t, kq, d, 2u, CM);
        y = coopMatMulAdd(k, t, y);
        z = coopMatMulAdd(q, t, z);
    }
    coopMatStore(y, part, s * 512u, 16u, CM);
    coopMatStore(z, part, s * 512u + 256u, 16u, CM);
    barrier();
    // a subgroup two value heads, a lane a column of them
    uint c = i % 16u, h = i / 16u;
    if (h >= VH) { return; }
    // of the lane's column: k(t) . k(c) and q(t) . k(c)
    float kk[16], qk[16];
    [[unroll]] for (uint t = 0u; t < 16u; t++) {
        uint j = c * 16u + t;
        kk[t] = part[j] + part[512u + j] + part[1024u + j] + part[1536u + j];
        j += 256u;
        qk[t] = part[j] + part[512u + j] + part[1024u + j] + part[1536u + j];
    }
    vec2 own = vec2(0.0);
    [[unroll]] for (uint e = 0u; e < VH; e++) { if (h == e) { own = r[e]; } }
    uint first = gl_SubgroupInvocationID & 16u;
    float f = 1.0, all = 1.0, w[16];
    float beta[16];
    precise float col[16];
    [[unroll]] for (uint t = 0u; t < 16u; t++) {
        vec2 o = subgroupShuffle(own, first + t);
        beta[t] = o.x;
        if (t > c) { f *= o.y; }
        if (t <= c) { all *= o.y; }
        w[t] = t >= c ? f : 0.0;
    }
    uint to = (gl_WorkGroupID.y * HV + kh * VH + h) * BLOCK;
    // (1 + L) N = beta, by columns: row t of N's column c is beta(t) (I - sum over i < t of c(i, t) k(t) . k(i) N(i, c))
    // = beta(t) (I - k(t) . sum), whose sums go by lanes: L's column i is lane i's
    float mine[16];
    [[unroll]] for (uint t = 0u; t < 16u; t++) { mine[t] = t > c ? -beta[t] * w[t] * kk[t] : 0.0; }
    [[unroll]] for (uint t = 0u; t < 16u; t++) { col[t] = t == c ? 1.0 : 0.0; }
    [[unroll]] for (uint j = 0u; j < 15u; j++) {
        [[unroll]] for (uint t = j + 1u; t < 16u; t++) { col[t] = fma(subgroupShuffle(mine[t], first + j), col[j], col[t]); }
    }
    [[unroll]] for (uint t = 0u; t < 4u; t++) {
        // (matrices by columns)
        H4(uvec2(m)).v[(to + AT_N + AT(c) * 16u) / 4u + t] = f16vec4(vec4(col[AT(4u * t)], col[AT(4u * t + 1u)], col[AT(4u * t + 2u)], col[AT(4u * t + 3u)]) * own.x);
        H4(uvec2(m)).v[(to + AT_T + AT(c) * 16u) / 4u + t] = f16vec4(
            w[AT(4u * t)] * qk[AT(4u * t)], w[AT(4u * t + 1u)] * qk[AT(4u * t + 1u)],
            w[AT(4u * t + 2u)] * qk[AT(4u * t + 2u)], w[AT(4u * t + 3u)] * qk[AT(4u * t + 3u)]
        );
    }
    V2(uvec2(m)).v[(to + AT_G) / 4u + AT(c)] = vec2(all, f);
}
