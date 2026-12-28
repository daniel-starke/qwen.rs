#version 450
#include "common.glsl"
#include "q3_code.glsl"
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_clustered : require
// A Q3_K matrix (`q3_code.glsl`) times the int8 activations of NP positions, 1 to 8, that have a scale
// per block of 256 (`q3_norm.glsl`): the weights are exactly the file's. A subgroup takes 32 rows.
// Grid: x z = rows / (32 SG), y = positions / NP: x workgroups of rows are gone over for all positions before the next.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint NP = 1;
const uint NB = K / 256u;
layout(push_constant) uniform Pc { U4 w; U4 x; F1 ts; F1 y; uint rows; };

void main() {
    uint l = gl_SubgroupInvocationID, g = (gl_WorkGroupID.z * gl_NumWorkGroups.x + gl_WorkGroupID.x) * gl_NumSubgroups + gl_SubgroupID, p0 = gl_WorkGroupID.y * NP;
    float acc[4 * NP];
    [[unroll]] for (uint i = 0u; i < 4u * NP; i++) { acc[i] = 0.0; }
    for (uint b = 0u; b < NB; b++) {
        uint at = (g * NB + b) * TURN;
        uvec4 lo[4], hi[2], sc = w.v[at + 192u + l];
        [[unroll]] for (uint q = 0u; q < 4u; q++) { lo[q] = w.v[at + q * 32u + l]; }
        [[unroll]] for (uint q = 0u; q < 2u; q++) { hi[q] = w.v[at + (4u + q) * 32u + l]; }
        H1 d = H1(w);
        float dr[4];
        [[unroll]] for (uint q = 0u; q < 4u; q++) { dr[q] = float(d.v[(at + 224u) * 8u + q * 8u + l / 4u]); }
        uvec4 xv[NP][4];
        ivec4 less[NP];
        float t[NP];
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            t[p] = ts.v[(p0 + p) * NB + b];
            [[unroll]] for (uint s = 0u; s < 4u; s++) {
                xv[p][s] = x.v[((p0 + p) * K + b * 256u) / 16u + (l % 4u) * 4u + s];
                int o = 0;
                [[unroll]] for (uint j = 0u; j < 4u; j++) { o += dotPacked4x8EXT(int(xv[p][s][j]), 0x04040404); }
                less[p][s] = o;
            }
        }
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            int sum[NP];
            [[unroll]] for (uint p = 0u; p < NP; p++) { sum[p] = 0; }
            [[unroll]] for (uint s = 0u; s < 4u; s++) {
                uint h = hi[q / 2u][2u * (q % 2u) + s / 2u] >> (4u * (s % 2u));
                int dot[NP];
                [[unroll]] for (uint p = 0u; p < NP; p++) { dot[p] = -less[p][s]; }
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    int c = int(((lo[q][s] >> (2u * j)) & 0x03030303u) | (((h >> j) & 0x01010101u) << 2u));
                    [[unroll]] for (uint p = 0u; p < NP; p++) { dot[p] += dotPacked4x8EXT(c, int(xv[p][s][j])); }
                }
                int f = bitfieldExtract(int(sc[q]), int(6u * s), 6);
                [[unroll]] for (uint p = 0u; p < NP; p++) { sum[p] += dot[p] * f; }
            }
            [[unroll]] for (uint p = 0u; p < NP; p++) {
                precise float a = float(sum[p]) * dr[q];
                a = a * t[p];
                a = acc[q * NP + p] + a;
                acc[q * NP + p] = a;
            }
        }
    }
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            float a = subgroupClusteredAdd(acc[q * NP + p], 4u);
            if (l % 4u == 0u) { y.v[(p0 + p) * rows + g * 32u + 8u * q + l / 4u] = a; }
        }
    }
}
