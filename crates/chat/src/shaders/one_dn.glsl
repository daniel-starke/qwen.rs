#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
// Down of the 8 experts of 1 to 8 positions on the transformed results `h`
// [n][8][512] of `one_gu.glsl`, and their weighted sum `y` [n][2048].
// A row of one expert is only 256 bytes, half of what a subgroup loads at once,
// so a subgroup takes 4 rows of all 8 experts.
// Grid: x = 2048 / (4 SG), y = positions.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { Table tab; F1 rs; Picks pick; V4 h; F1 y; };
// uvec4 of a row; lanes an expert takes of a subgroup, half of them if its row
// fits
#define NQ (FE / 32u)
const uint PL = NQ <= 16u ? 16u : 32u;

void main() {
    uint t = gl_WorkGroupID.y, l = gl_SubgroupInvocationID;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    vec4 acc = vec4(0.0);
    uint k = l % PL;
    [[unroll]] for (uint i = l; i < TOPK * PL; i += 32u) {
        uint z = t * TOPK + i / PL;
        if (NQ != PL && k >= NQ) { continue; }
        Pick p = pick.v[z];
        U4 e = U4(tab.at[p.id]);
        vec4 xe[4], xo[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            uint at = z * (FE / 4u) + 8u * k + 2u * j;
            vec4 a = h.v[at], b = h.v[at + 1u];
            xe[j] = vec4(a.xz, b.xz);
            xo[j] = vec4(a.yw, b.yw);
        }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uvec4 q = e.v[GU4 + (r0 + r) * NQ + k];
            float s = 0.0;
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                s += dot(even(q[j]), xe[j]) + dot(odd(q[j]), xo[j]);
            }
            acc[r] += s * p.w * rs.v[p.id * SCALES + 2u * FE + r0 + r];
        }
    }
    acc = subgroupAdd(acc);
    if (l < 4u) { y.v[t * W + r0 + l] = acc[l]; }
}
