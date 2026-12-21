#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
#include "trellis.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// `one_dn.glsl` for experts in the trellis code. A subgroup takes ROWS rows of
// all 8 experts, r0, r0 + 16, .., which follow each other in a group of `trellis.glsl`.
// The activations are int8 with a scale per expert, as in `one_gut.glsl`.
// The picks come resolved, and what is read is kept, as there.
// Grid: x = 2048 / (ROWS SG), y = positions.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { Ress res; F1 rs; U4 h; F1 ts; F1 y; };
// uvec4 of a row; lanes an expert takes of a subgroup, half of them if its row
// fits
#define NQ (FE / 32u)
const uint PL = NQ <= 16u ? 16u : 32u;
#define ROWS 2u

void main() {
    uint t = gl_WorkGroupID.y, l = gl_SubgroupInvocationID, k = l % PL;
    uint g = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint r0 = (g & ~15u) * ROWS + (g & 15u);
    bool end = (r0 & 240u) == 256u - ROWS * 16u;
    float acc[ROWS];
    [[unroll]] for (uint r = 0u; r < ROWS; r++) { acc[r] = 0.0; }
    [[unroll]] for (uint i = l; i < TOPK * PL; i += 32u) {
        uint z = t * TOPK + i / PL;
        if (NQ != PL && k >= NQ) { continue; }
        Res p = res.v[z];
        U4 e = U4(p.at);
        bool keep = any(notEqual(p.keep, uvec2(0u)));
        uvec4 xe = h.v[z * 2u * NQ + 2u * k], xo = h.v[z * 2u * NQ + 2u * k + 1u];
        float f = p.w * ts.v[z];
        [[unroll]] for (uint r = 0u; r < ROWS; r++) {
            uint at = GU4 + (r0 + r * 16u) * NQ + k;
            uvec4 q = e.v[at];
            if (keep) { U4(p.keep).v[at] = q; }
            // what follows a row's last two lanes starts the next row
            bool last = r == ROWS - 1u && end;
            uvec4 n = subgroupShuffle(k < 2u && !last ? e.v[at + 16u * NQ] : q, (l & ~(PL - 1u)) + (k + 2u) % NQ);
            if (last && k >= NQ - 2u) { n = q; }
            acc[r] += float(product(q, n, xe, xo)) * f * rs.v[p.id * SCALES + 2u * FE + r0 + r * 16u];
        }
    }
    [[unroll]] for (uint r = 0u; r < ROWS; r++) {
        float s = subgroupAdd(acc[r]);
        if (l == r) { y.v[t * W + r0 + r * 16u] = s; }
    }
}
