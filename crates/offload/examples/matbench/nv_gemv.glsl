#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../chat/src/shaders/common.glsl"
#extension GL_EXT_integer_dot_product : require
// NVFP4 weights times 1 to 8 positions (`matbench nv`, layouts there):
//   y[p][r] = g ts[p] sum_b s[r][b] sum_(k in b) w[r][k] x[p][k].
// int8 activations: the codes become small integers, a block's sum is one. -DXF: f16 ones, the codes
// become f16. A subgroup takes 4 rows, its lanes 32 weights of each: two blocks.
// Grid: x = rows / (4 SG).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 6656;
layout(constant_id = 2) const uint NP = 1;
#ifdef XF
#define XB H4
#define XT f16vec4
#define PER 4u
#else
#define XB U4
#define XT uvec4
#define PER 1u
#endif
layout(push_constant) uniform Pc { U4 w; U1 s; XB x; F1 ts; F1 y; uint rows; float g; };

// twice the values of 4 codes, the low halves of the bytes, as signed bytes; no code is a negative zero
uint small(uint c) {
    uint h = (c >> 2u) & 0x01010101u, m = (c >> 1u) & 0x01010101u, l = c & 0x01010101u;
    uint v = (l & ~h) | (((m & ~h) | (h & ~m & l)) << 1u) | ((h & (~m | l)) << 2u) | ((h & m) << 3u);
    uint n = (c >> 3u) & 0x01010101u;
    return (v ^ (n * 255u)) + n;
}
// 2^-14 times the values of the codes in bits 0 to 3 and 16 to 19: an f16 has a longer exponent only
f16vec2 pair16(uint c) { return unpackFloat2x16(((c & 0x00070007u) << 9u) | ((c & 0x00080008u) << 12u)); }

// 2^-8 times a scale
float scale(uint c) { return unpackHalf2x16((c & 255u) << 7u).x; }

void main() {
    uint l = gl_SubgroupInvocationID, r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    const uint nq = K / 32u;
    vec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = vec4(0.0); }
    for (uint i = l; i < nq; i += 32u) {
        uvec4 v[4];
        [[unroll]] for (uint r = 0u; r < 4u; r++) { v[r] = w.v[(r0 + r) * nq + i]; }
        uvec2 sc;
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            sc[h] = s.v[((r0 / 16u) * (K / 16u) + 2u * i + h) * 4u + (r0 & 15u) / 4u];
        }
        XT xv[NP * 2u * PER];
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            [[unroll]] for (uint j = 0u; j < 2u * PER; j++) {
                xv[p * 2u * PER + j] = x.v[(p * nq + i) * 2u * PER + j];
#ifdef XF
                xv[p * 2u * PER + j] *= float16_t(8192.0);
#endif
            }
        }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            [[unroll]] for (uint h = 0u; h < 2u; h++) {
                float by = scale(sc[h] >> (8u * r));
#ifdef XF
                f16vec2 a[NP];
                [[unroll]] for (uint p = 0u; p < NP; p++) { a[p] = f16vec2(0.0); }
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    uint c = v[r][j] >> (4u * h);
                    f16vec2 e = pair16(c & 0x000F000Fu), o = pair16((c >> 8u) & 0x000F000Fu);
                    [[unroll]] for (uint p = 0u; p < NP; p++) {
                        f16vec4 q = xv[(p * 2u + h) * 4u + j];
                        a[p] = fma(e, q.xz, a[p]);
                        a[p] = fma(o, q.yw, a[p]);
                    }
                }
                [[unroll]] for (uint p = 0u; p < NP; p++) {
                    precise float t = float(a[p].x) + float(a[p].y);
                    acc[p][r] = fma(t, by, acc[p][r]);
                }
#else
                uvec4 q = (v[r] >> (4u * h)) & 0x0F0F0F0Fu;
                [[unroll]] for (uint j = 0u; j < 4u; j++) { q[j] = small(q[j]); }
                [[unroll]] for (uint p = 0u; p < NP; p++) {
                    int t = 0;
                    [[unroll]] for (uint j = 0u; j < 4u; j++) { t += dotPacked4x8EXT(int(q[j]), int(xv[p * 2u + h][j])); }
                    acc[p][r] = fma(float(t), by, acc[p][r]);
                }
#endif
            }
        }
    }
#ifdef XF
    const float f = 256.0 * 2.0;
#else
    const float f = 256.0 / 2.0;
#endif
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        vec4 t = subgroupAdd(acc[p]);
        if (l < 4u) { y.v[p * rows + r0 + l] = t[l] * (f * g) * ts.v[p]; }
    }
}
