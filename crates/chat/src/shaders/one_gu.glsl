#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
// Gate, up and SwiGLU of the 8 experts of 1 to 8 positions, on the transformed
// f32 activations `x` [n][2048]; their results `h` [n][8][512].
// A subgroup takes 2 gate rows and the same 2 up rows, its lanes 16 bytes of
// each. Grid: x = 512 / (2 SG), y = 8, z = positions.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { Table tab; F1 rs; Picks pick; V4 x; F1 h; };
// uvec4 of a row
#define NQ (W / 32u)

void main() {
    uint t = gl_WorkGroupID.z, z = t * TOPK + gl_WorkGroupID.y, l = gl_SubgroupInvocationID;
    uint id = pick.v[z].id;
    U4 e = U4(tab.at[id]);
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 2u;
    vec4 acc = vec4(0.0);
    [[unroll]] for (uint i = l; i < NQ; i += 32u) {
        vec4 xe[4], xo[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            vec4 a = x.v[t * W4 + 8u * i + 2u * j], b = x.v[t * W4 + 8u * i + 2u * j + 1u];
            xe[j] = vec4(a.xz, b.xz);
            xo[j] = vec4(a.yw, b.yw);
        }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uvec4 q = e.v[(r0 + (r & 1u) + (r >> 1u) * FE) * NQ + i];
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                acc[r] += dot(even(q[j]), xe[j]) + dot(odd(q[j]), xo[j]);
            }
        }
    }
    acc = subgroupAdd(acc);
    if (l < 2u) {
        uint r = r0 + l, b = id * SCALES + r;
        float g = acc[l] * rs.v[b], u = acc[l + 2u] * rs.v[b + FE];
        h.v[z * FE + neuron(r)] = g / (1.0 + exp(-g)) * u;
    }
}
