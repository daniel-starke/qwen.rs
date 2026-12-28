#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
#include "keys.glsl"
// The attention of a few rows, first step: a group of up to 8 rows of one sequence, at consecutive
// positions, over one page of its keys. `att1.glsl` puts the pages together. A page is a task `task`:
// the group, the page's entry in `tab`, its first position, the position of the group's first row.
// A workgroup takes the two query heads that share a head of the keys, the rows of `q` [group][16][8][128]
// f16 as one tile. A step waits for memory, and a call of a few texts has far fewer subgroups than the card has
// room for: so each of the four has a quarter of the page's keys, whose scores it makes, and once all know the
// page's largest score of each query, the weights of all keys go through shared memory, and each subgroup sums a
// quarter of the values' channels over the page. The four lanes 4 j .. 4 j + 3 hold rows j and j + 8 of a tile.
// To `sums` [task][8][16][128] f32, and to `tops` [task][8][16] the largest score and the sum of the weights.
// Where a page's sums end up does not depend on what else is in the call, so that a row has the same bits in
// any.
// Grid: x = 8, y = tasks.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { H1 q; U4 task; V2U tab; F1 sums; V2 tops; uint layer; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// of the elements 0-7 of a tile that a lane holds: which of its two rows, the column
#define HALF(e) ((e) >> 2u)
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))

// tiles of 16 keys: of a page, and of a subgroup's part
#define TILES (PG / 16u)
#define MINE (TILES / 4u)
// of each subgroup and four lanes: the largest scores of the two rows, then the sums of their weights
shared vec2 most[4u * 8u];
// the weights as the lanes hold them, f16
shared uvec4 weights[TILES * 32u];

void main() {
    uint h = gl_WorkGroupID.x, y = gl_WorkGroupID.y, l = gl_SubgroupInvocationID, me = gl_SubgroupID;
    uvec4 job = task.v[y];
    H1 k = H1(tab.v[job.y]);
    uint at = layer * 2u * VALS + h * PG * 128u;
    // the positions of the lane's two rows
    uvec2 row = job.w + (l >> 2u) % 8u + uvec2(0u);
    // the page's tiles that the group sees
    uint tiles = (min(PG, job.w + 8u - job.z) + 15u) / 16u;
    AM a[8];
    [[unroll]] for (uint d = 0u; d < 8u; d++) {
        coopMatLoad(a[d], q.v, ((job.x * 16u + h * 2u) * 8u) * 128u + d * 16u, 128u, RM);
    }
    ACC s[MINE];
    vec2 top = vec2(-1e30);
    [[unroll]] for (uint i = 0u; i < MINE; i++) {
        uint t = me * MINE + i;
        s[i] = ACC(-1e30);
        if (t < tiles) {
            BM ks[8];
            [[unroll]] for (uint d = 0u; d < 8u; d++) { coopMatLoad(ks[d], k.v, at + t * 2048u + d * 256u, 16u, CM); }
            ACC c = ACC(0.0);
            [[unroll]] for (uint d = 0u; d < 8u; d++) { c = coopMatMulAdd(a[d], ks[d], c); }
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                if (job.z + t * 16u + COL(e) > row[HALF(e)]) { c[e] = -1e30; }
                top[HALF(e)] = max(top[HALF(e)], c[e]);
            }
            s[i] = c;
        }
    }
    top = subgroupClusteredMax(top, 4u);
    if (l % 4u == 0u) { most[me * 8u + l / 4u] = top; }
    barrier();
    [[unroll]] for (uint i = 0u; i < 4u; i++) { top = max(top, most[i * 8u + l / 4u]); }
    vec2 sum = vec2(0.0);
    [[unroll]] for (uint i = 0u; i < MINE; i++) {
        f16vec4 w[2];
        [[unroll]] for (uint e = 0u; e < 8u; e++) {
            float16_t p = float16_t(exp(s[i][e] - top[HALF(e)]));
            w[HALF(e)][e & 3u] = p;
            sum[HALF(e)] += float(p);
        }
        weights[(me * MINE + i) * 32u + l] = uvec4(packFloat2x16(w[0].xy), packFloat2x16(w[0].zw),
            packFloat2x16(w[1].xy), packFloat2x16(w[1].zw));
    }
    sum = subgroupClusteredAdd(sum, 4u);
    barrier();
    if (l % 4u == 0u) { most[me * 8u + l / 4u] = sum; }
    // (each subgroup has two of the eight tiles of channels)
    ACC acc[2];
    acc[0] = acc[1] = ACC(0.0);
    [[dont_unroll]] for (uint t = 0u; t < tiles; t += 4u) {
        BM vs[8];
        [[unroll]] for (uint i = 0u; i < 8u; i++) {
            coopMatLoad(vs[i], k.v, at + VALS + (t + i / 2u) * 2048u + (me * 2u + i % 2u) * 256u, 16u, RM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            uvec4 p = weights[(t + i) * 32u + l];
            f16vec4 v[2] = f16vec4[2](f16vec4(unpackFloat2x16(p.x), unpackFloat2x16(p.y)),
                f16vec4(unpackFloat2x16(p.z), unpackFloat2x16(p.w)));
            AM w;
            [[unroll]] for (uint e = 0u; e < 8u; e++) { w[e] = v[HALF(e)][e & 3u]; }
            [[unroll]] for (uint d = 0u; d < 2u; d++) {
                acc[d] = acc[d] + ACC(coopMatMulAdd(w, vs[i * 2u + d], HAC(0.0)));
            }
        }
    }
    barrier();
    uint to = (y * 8u + h) * 16u;
    [[unroll]] for (uint d = 0u; d < 2u; d++) {
        coopMatStore(acc[d], sums.v, to * 128u + (me * 2u + d) * 16u, 128u, RM);
    }
    if (me == 0u && l % 4u == 0u) {
        precise vec2 all = vec2(0.0);
        [[unroll]] for (uint i = 0u; i < 4u; i++) { all += most[i * 8u + l / 4u]; }
        tops.v[to + l / 4u] = vec2(top.x, all.x);
        tops.v[to + l / 4u + 8u] = vec2(top.y, all.y);
    }
}
