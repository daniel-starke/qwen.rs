#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
#include "trellis.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// `one_gu.glsl` for experts in the trellis code. A subgroup takes a group of
// `trellis.glsl`: rows r0 and r0 + 16 of gate and up. The activations are int8,
// `act.glsl`'s OUT 3, with a scale per position.
// The picks come resolved (`res`, `route.glsl`). What is read of an expert with a slot
// to keep it goes there too.
// Grid: x = 512 / (2 SG), y = 8, z = positions.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { Ress res; F1 rs; U4 x; F1 ts; F1 h; };
// uvec4 of a row
#define NQ (W / 32u)

void main() {
    uint t = gl_WorkGroupID.z, z = t * TOPK + gl_WorkGroupID.y, l = gl_SubgroupInvocationID;
    Res p = res.v[z];
    uint id = p.id, g = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
    uint r0 = (g & ~15u) * 2u + (g & 15u);
    U4 e = U4(p.at);
    bool keep = any(notEqual(p.keep, uvec2(0u)));
    ivec4 sum = ivec4(0);
    [[unroll]] for (uint i0 = 0u; i0 < NQ; i0 += 32u) {
        // the lanes of this turn
        uint i = i0 + l, lanes = min(32u, NQ - i0);
        bool tail = i0 + lanes == NQ;
        if (lanes < 32u && l >= lanes) { continue; }
        uvec4 xe = x.v[t * 2u * NQ + 2u * i], xo = x.v[t * 2u * NQ + 2u * i + 1u];
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uint at = (r0 + (r & 1u) * 16u + (r >> 1u) * FE) * NQ + i;
            uvec4 q = e.v[at];
            if (keep) { U4(p.keep).v[at] = q; }
            // What follows comes from the lane 2 further on; the last two want the start of the
            // row's next turn or of the next row. Loading it again would cost a lot where the
            // experts are in host memory.
            bool end = r == 3u && tail;
            uint to = !tail ? at + lanes : at - i0 + ((r & 1u) == 0u ? 16u * NQ : (FE - 16u) * NQ);
            uvec4 n = subgroupShuffle(l < 2u && !end ? e.v[to] : q, (l + 2u) % lanes);
            if (end && l >= lanes - 2u) { n = q; }
            sum[r] += product(q, n, xe, xo);
        }
    }
    vec4 acc = vec4(subgroupAdd(sum)) * ts.v[t];
    if (l < 2u) {
        uint r = r0 + l * 16u, b = id * SCALES + r;
        float g = acc[l] * rs.v[b], u = acc[l + 2u] * rs.v[b + FE];
        h.v[z * FE + neuron(r)] = g / (1.0 + exp(-g)) * u;
    }
}
