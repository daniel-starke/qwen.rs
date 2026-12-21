#version 450
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// GEMV for a few positions (`matbench gemv`), the product and weight
// layouts of `gemm_cm.glsl`.
//
//   -DW4  int4 weights, else int8
//   -DDP  int8 activations and packed 4x8 dot products
//   -DXH  f16 activations and products, summed in f32 per 16 bytes of weights
//   else  f32 activations
//
// A subgroup takes NR rows, its lanes 16 bytes of every row each. With W4
// the activation is stored even elements first, per 32 elements.
// Grid: x = rows / (NR subgroups per workgroup), z = experts from `e0` on.
layout(local_size_x_id = 4) in;
layout(constant_id = 0) const uint K = 2048;
layout(constant_id = 1) const uint ROWS = 1024;
layout(constant_id = 2) const uint NR = 4;
layout(constant_id = 3) const uint NP = 1;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
#ifdef DP
layout(set = 0, binding = 1, std430) readonly buffer X { uvec4 x[]; };
#elif defined(XH)
layout(set = 0, binding = 1, std430) readonly buffer X { f16vec4 x[]; };
#define V4 f16vec4
#else
layout(set = 0, binding = 1, std430) readonly buffer X { vec4 x[]; };
#define V4 vec4
#endif
layout(set = 0, binding = 2, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 3, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 4, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint tokens; uint xmask; uint e0; };

#ifdef W4
#define PER 32u
#else
#define PER 16u
#endif
#ifndef DP
V4 sb(uint v) { return V4(unpack8(int(v))); }
#ifdef W4
V4 lo(uint v) { return V4(unpack8(int((v << 4u) & 0xF0F0F0F0u)) >> int8_t(4)); }
V4 hi(uint v) { return V4(unpack8(int(v & 0xF0F0F0F0u)) >> int8_t(4)); }
#endif
#endif

void main() {
    uint e = e0 + gl_WorkGroupID.z, l = gl_SubgroupInvocationID;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * NR;
    uint xr = (e * tokens) & xmask;
    const uint nq = K / PER;
#ifdef DP
    int acc[NR * NP];
#else
    float acc[NR * NP];
#endif
    [[unroll]] for (uint i = 0u; i < NR * NP; i++) { acc[i] = 0; }
    for (uint i = l; i < nq; i += 32u) {
        uvec4 q[NR];
        [[unroll]] for (uint r = 0u; r < NR; r++) { q[r] = w[(e * ROWS + r0 + r) * nq + i]; }
        [[unroll]] for (uint p = 0u; p < NP; p++) {
#ifdef DP
#ifdef W4
            uint xb = (xr + p) * (K / 16u) + 2u * i;
            ivec4 xe = ivec4(x[xb]), xo = ivec4(x[xb + 1u]);
            [[unroll]] for (uint r = 0u; r < NR; r++) {
                uvec4 a = (q[r] & 0x0F0F0F0Fu), b = (q[r] >> 4u) & 0x0F0F0F0Fu;
                a |= (a & 0x08080808u) * 0x1Eu;
                b |= (b & 0x08080808u) * 0x1Eu;
                int c = acc[r * NP + p];
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    c = dotPacked4x8AccSatEXT(int(a[j]), xe[j], c);
                    c = dotPacked4x8AccSatEXT(int(b[j]), xo[j], c);
                }
                acc[r * NP + p] = c;
            }
#else
            ivec4 xv = ivec4(x[(xr + p) * (K / 16u) + i]);
            [[unroll]] for (uint r = 0u; r < NR; r++) {
                int c = acc[r * NP + p];
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    c = dotPacked4x8AccSatEXT(int(q[r][j]), xv[j], c);
                }
                acc[r * NP + p] = c;
            }
#endif
#else
#ifdef W4
            uint xb = (xr + p) * (K / 4u) + 8u * i;
            V4 xe[4], xo[4];
            [[unroll]] for (uint j = 0u; j < 4u; j++) { xe[j] = x[xb + j]; xo[j] = x[xb + 4u + j]; }
            [[unroll]] for (uint r = 0u; r < NR; r++) {
                V4 s = lo(q[r].x) * xe[0];
                [[unroll]] for (uint j = 1u; j < 4u; j++) { s = fma(lo(q[r][j]), xe[j], s); }
                [[unroll]] for (uint j = 0u; j < 4u; j++) { s = fma(hi(q[r][j]), xo[j], s); }
                acc[r * NP + p] += float(s.x) + float(s.y) + float(s.z) + float(s.w);
            }
#else
            uint xb = (xr + p) * (K / 4u) + 4u * i;
            V4 xv[4];
            [[unroll]] for (uint j = 0u; j < 4u; j++) { xv[j] = x[xb + j]; }
            [[unroll]] for (uint r = 0u; r < NR; r++) {
                V4 s = sb(q[r].x) * xv[0];
                [[unroll]] for (uint j = 1u; j < 4u; j++) { s = fma(sb(q[r][j]), xv[j], s); }
                acc[r * NP + p] += float(s.x) + float(s.y) + float(s.z) + float(s.w);
            }
#endif
#endif
        }
    }
    [[unroll]] for (uint r = 0u; r < NR; r++) {
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            float s = float(subgroupAdd(acc[r * NP + p]));
            if (l == r) {
                y[(e * tokens + p) * ROWS + r0 + r] = s * rs[e * ROWS + r0 + r] * ts[xr + p];
            }
        }
    }
}
