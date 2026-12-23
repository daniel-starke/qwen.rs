#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// The VAE's mid-block attention, one head of all C channels over the `n` pixels: queries `q`,
// keys `k` and values `v` [n][C] f16 (`vae_qkv.glsl`, rows up to a multiple of 16) to `o` [n][C]
// f32, up to the same row.
// The workgroup takes 16 BQ queries and goes through the keys once, 16 at a time. Each of its
// eight subgroups has C / 8 of the channels: its part of the scores, which add up through shared
// memory, and its channels of the weighted values. The softmax is `dit_att.glsl`'s: relative to
// the largest score so far, the sums in registers, the four lanes 4j .. 4j + 3 with rows j and
// j + 8 of a 16 x 16 matrix; a step's weighted values in f16, scores and steps in f32.
// Grid: x = queries / (16 BQ).
layout(local_size_x = 256) in;
// a multiple of 128
layout(constant_id = 0) const uint C = 1152;
layout(constant_id = 1) const uint BQ = 1;
layout(push_constant) uniform Pc { H1 q; H1 k; H1 v; F1 o; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// of the elements 0-7 of a matrix that a lane holds: which of its two rows, the column
#define HALF(e) ((e) >> 2u)
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))
// tiles of a subgroup; its parts of the scores of two steps
const uint CT = C / 128u, NP = 2048u * BQ;
shared float parts[2u * NP];

void main() {
    uint q0 = gl_WorkGroupID.x * 16u * BQ, rows = (n + 15u) & ~15u, c0 = gl_SubgroupID * CT * 16u;
    if (q0 >= rows) { return; }
    AM a[BQ * CT];
    ACC acc[BQ * CT];
    // of the lane's two rows of a tile: the largest score, the sum of the weights
    vec2 top[BQ], sum[BQ];
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        top[i] = vec2(-1e30);
        sum[i] = vec2(0.0);
        // (a workgroup's last queries may not be there: it computes the last ones there are again)
        uint row = min(q0 + i * 16u, rows - 16u);
        [[unroll]] for (uint d = 0u; d < CT; d++) {
            coopMatLoad(a[i * CT + d], q.v, row * C + c0 + d * 16u, C, RM);
            acc[i * CT + d] = ACC(0.0);
        }
    }
    [[dont_unroll]] for (uint t = 0u; t < rows; t += 16u) {
        ACC sc[BQ];
        [[unroll]] for (uint i = 0u; i < BQ; i++) { sc[i] = ACC(0.0); }
        [[unroll]] for (uint d = 0u; d < CT; d++) {
            BM b;
            coopMatLoad(b, k.v, t * C + c0 + d * 16u, C, CM);
            [[unroll]] for (uint i = 0u; i < BQ; i++) { sc[i] = coopMatMulAdd(a[i * CT + d], b, sc[i]); }
        }
        // (the other step's part may still be read)
        uint at = (t & 16u) * (NP / 16u) + gl_SubgroupInvocationID;
#define PART(g, i, e) parts[at + (((g) * BQ + (i)) * 8u + (e)) * 32u]
        [[unroll]] for (uint i = 0u; i < BQ; i++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) { PART(gl_SubgroupID, i, e) = sc[i][e]; }
        }
        barrier();
        AM w[BQ];
        vec2 less[BQ];
        [[unroll]] for (uint i = 0u; i < BQ; i++) {
            float s[8];
            vec2 r = top[i];
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                s[e] = 0.0;
                [[unroll]] for (uint g = 0u; g < 8u; g++) { s[e] += PART(g, i, e); }
                if (t + COL(e) >= n) { s[e] = -1e30; }
                r[HALF(e)] = max(r[HALF(e)], s[e]);
            }
            r = subgroupClusteredMax(r, 4u);
            less[i] = exp(top[i] - r);
            sum[i] *= less[i];
            top[i] = r;
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float16_t p = float16_t(exp(s[e] - r[HALF(e)]));
                w[i][e] = p;
                sum[i][HALF(e)] += float(p);
            }
        }
        [[unroll]] for (uint d = 0u; d < CT; d++) {
            BM b;
            coopMatLoad(b, v.v, t * C + c0 + d * 16u, C, RM);
            [[unroll]] for (uint i = 0u; i < BQ; i++) {
                HAC p = coopMatMulAdd(w[i], b, HAC(0.0));
                [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[i * CT + d][e] = fma(acc[i * CT + d][e], less[i][HALF(e)], float(p[e])); }
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < BQ; i++) {
        vec2 f = 1.0 / subgroupClusteredAdd(sum[i], 4u);
        [[unroll]] for (uint d = 0u; d < CT; d++) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[i * CT + d][e] *= f[HALF(e)]; }
            if (q0 + i * 16u < rows) { coopMatStore(acc[i * CT + d], o.v, (q0 + i * 16u) * C + c0 + d * 16u, C, RM); }
        }
    }
}
