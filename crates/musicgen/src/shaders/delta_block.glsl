#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/dims.glsl"
// The gated delta-net's recurrence of `chat`'s `recur.glsl`, for a head and a position t
//   s = g s;  d = beta (v - s^T k);  s += k d^T;  o = s^T q
// over blocks of 16 positions, as matrices (rows k, q, v of the block's positions, s before it):
//   d = N v - W s,  o = Y v + X s,  s' = G s + U d
// This makes them for a head and a block, which needs no state, so that all blocks can be made at once;
// `delta_recur.glsl` goes through them. With c the product of the g between two positions, G of all up to
// one, L = beta c (k . k) below the diagonal and T = c (q . k) up to it:
//   N = (1 + L)^-1 beta,  W = N G k,  Y = T N,  X = G q - T W,  U = c k^T up to the block's end
// `x` [n][32 + HV][128] f16 (`delta_conv.glsl`), `bg` [n][HV] (beta, g). With BACK the blocks go from the last
// position to the first. Positions behind the end change nothing.
// Grid: x = HV, y = blocks.
layout(local_size_x = 128) in;
layout(constant_id = 0) const bool BACK = false;
#include "delta.glsl"
layout(push_constant) uniform Pc { H4 x; V2 bg; H1 o; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// keys and queries [16][128], the keys' and the values' columns [128][16]; -W's, where the values were
shared float16_t k[2048], q[2048], kt[2048], wt[2048];
shared float part[4u * 512u];
shared float beta[16], g[16], all[16], end[16];
shared float kk[256], qk[256];
// N and T by rows, N by columns, and what W is made with
shared float16_t nr[256], tr[256], nc[256], nw[256];

void main() {
    uint h = gl_WorkGroupID.x, b = gl_WorkGroupID.y * 16u, i = LANE, s = gl_SubgroupID;
    uint kh = h / (HV / 16u), to = (gl_WorkGroupID.y * HV + h) * BLOCK;
    f16vec4 a[12];
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = i + e * 128u, p = b + j / 32u, at = (BACK ? n - 1u - p : p) * QKV4 + j % 32u;
        bool there = p < n;
        a[e * 3u] = there ? x.v[at + kh * 32u] : f16vec4(0.0);
        a[e * 3u + 1u] = there ? x.v[at + (16u + kh) * 32u] : f16vec4(0.0);
        a[e * 3u + 2u] = there ? x.v[at + (32u + h) * 32u] : f16vec4(0.0);
    }
    if (i < 16u) {
        uint p = b + i;
        vec2 r = p < n ? bg.v[(BACK ? n - 1u - p : p) * HV + h] : vec2(0.0, 1.0);
        beta[i] = r.x;
        g[i] = r.y;
    }
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = i + e * 128u, t = j / 32u;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            uint d = j % 32u * 4u + c;
            q[t * 128u + d] = a[e * 3u][c];
            k[t * 128u + d] = a[e * 3u + 1u][c];
            kt[d * 16u + t] = a[e * 3u + 1u][c];
            wt[d * 16u + t] = a[e * 3u + 2u][c];
        }
    }
    barrier();
    ACC y = ACC(0.0), z = ACC(0.0);
    [[unroll]] for (uint u = 0u; u < 2u; u++) {
        AM m, l;
        BM r;
        uint d = s * 32u + u * 16u;
        coopMatLoad(m, k, d, 128u, RM);
        coopMatLoad(l, q, d, 128u, RM);
        coopMatLoad(r, k, d, 128u, CM);
        y = coopMatMulAdd(m, r, y);
        z = coopMatMulAdd(l, r, z);
    }
    coopMatStore(y, part, s * 512u, 16u, RM);
    coopMatStore(z, part, s * 512u + 256u, 16u, RM);
    barrier();
    [[unroll]] for (uint e = 0u; e < 2u; e++) {
        uint j = e * 128u + i;
        kk[j] = part[j] + part[512u + j] + part[1024u + j] + part[1536u + j];
        j += 256u;
        qk[j - 256u] = part[j] + part[512u + j] + part[1024u + j] + part[1536u + j];
    }
    if (i == 0u) {
        float p = 1.0;
        [[unroll]] for (uint t = 0u; t < 16u; t++) {
            p *= g[t];
            all[t] = p;
        }
    }
    barrier();
    if (i < 16u) {
        // column i of T, and of L times -1
        float c = 1.0, l[16];
        [[unroll]] for (uint t = 0u; t < 16u; t++) {
            if (t > i) { c *= g[t]; }
            tr[t * 16u + i] = float16_t(t >= i ? c * qk[t * 16u + i] : 0.0);
            part[t * 16u + i] = t > i ? -beta[t] * c * kk[t * 16u + i] : 0.0;
        }
        end[i] = c;
    }
    barrier();
    if (i < 16u) {
        // column i of the inverse
        float m[16];
        [[unroll]] for (uint t = 0u; t < 16u; t++) {
            float v = t == i ? 1.0 : 0.0;
            [[unroll]] for (uint j = 0u; j < t; j++) { v += part[t * 16u + j] * m[j]; }
            m[t] = v;
        }
        [[unroll]] for (uint t = 0u; t < 16u; t++) {
            float16_t v = float16_t(m[t] * beta[i]);
            nr[t * 16u + i] = v;
            nc[i * 16u + t] = v;
            nw[t * 16u + i] = float16_t(-m[t] * beta[i] * all[i]);
            o.v[to + AT_N + t * 16u + i] = v;
        }
    }
    // (whole vectors: single values would each be a write)
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = (i + e * 128u) * 4u;
        f16vec4 p, r;
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            q[j + c] = float16_t(float(q[j + c]) * all[j / 128u]);
            p[c] = float16_t(float(kt[j + c]) * end[j % 16u + c]);
            r[c] = wt[j + c];
        }
        H4(uvec2(o)).v[(to + AT_U + j) / 4u] = p;
        H4(uvec2(o)).v[(to + AT_V + j) / 4u] = r;
    }
    if (i == 0u) { F1(uvec2(o)).v[(to + AT_G) / 2u] = all[15]; }
    barrier();
    AM m, t;
    coopMatLoad(m, nw, 0u, 16u, RM);
    coopMatLoad(t, tr, 0u, 16u, RM);
    [[unroll]] for (uint u = 0u; u < 2u; u++) {
        BM r;
        uint d = s * 32u + u * 16u;
        coopMatLoad(r, kt, d * 16u, 16u, CM);
        HAC w = HAC(coopMatMulAdd(m, r, ACC(0.0)));
        coopMatStore(w, wt, d * 16u, 16u, CM);
        coopMatStore(w, o.v, to + AT_W + d, 128u, RM);
    }
    barrier();
    [[unroll]] for (uint u = 0u; u < 2u; u++) {
        BM r;
        HAC p;
        uint d = s * 32u + u * 16u;
        coopMatLoad(r, wt, d * 16u, 16u, CM);
        coopMatLoad(p, q, d, 128u, RM);
        coopMatStore(HAC(coopMatMulAdd(t, r, ACC(p))), o.v, to + AT_X + d, 128u, RM);
    }
    if (s == 0u) {
        BM r;
        coopMatLoad(r, nc, 0u, 16u, CM);
        coopMatStore(HAC(coopMatMulAdd(t, r, ACC(0.0))), o.v, to + AT_Y, 16u, RM);
    }
}
