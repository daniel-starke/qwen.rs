#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// Gate, up and SwiGLU of one token's 8 experts (`matbench token`), on the
// weight layout of `ex_gemm.glsl`, f16 activations. The weights are read where
// the pick says, in VRAM or in host memory in place. A subgroup takes 2 gate rows and the same 2 up rows, its lanes 16 bytes of each.
// Grid: x = 512 / (2 SG), z = experts.
#define FE 512u
#define NQ 64u
layout(local_size_x_id = 0) in;
struct Pick { uvec2 at; uint id; float w; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Expert { uvec4 w[]; };
layout(set = 0, binding = 0, std430) readonly buffer X { f16vec4 x[]; };
layout(set = 0, binding = 1, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 2, std430) readonly buffer Pk { Pick pick[]; };
layout(set = 0, binding = 3, std430) writeonly buffer H { float16_t h[]; };
layout(push_constant) uniform Pc { uint layer; };

f16vec4 lo(uint v) { return f16vec4(unpack8(int((v << 4u) & 0xF0F0F0F0u)) >> int8_t(4)); }
f16vec4 hi(uint v) { return f16vec4(unpack8(int(v & 0xF0F0F0F0u)) >> int8_t(4)); }

void main() {
    uint z = gl_WorkGroupID.z, l = gl_SubgroupInvocationID;
    Pick p = pick[layer * 8u + z];
    Expert e = Expert(p.at);
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 2u;
    vec4 acc = vec4(0.0);
    [[unroll]] for (uint i = l; i < NQ; i += 32u) {
        f16vec4 xe[4], xo[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) { xe[j] = x[8u * i + j]; xo[j] = x[8u * i + 4u + j]; }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uint at = (r0 + (r & 1u) + (r >> 1u) * FE) * NQ + i;
            uvec4 q = e.w[at];
            f16vec4 a = lo(q.x) * xe[0];
            [[unroll]] for (uint j = 1u; j < 4u; j++) { a = fma(lo(q[j]), xe[j], a); }
            [[unroll]] for (uint j = 0u; j < 4u; j++) { a = fma(hi(q[j]), xo[j], a); }
            acc[r] += float(a.x) + float(a.y) + float(a.z) + float(a.w);
        }
    }
    acc = subgroupAdd(acc);
    if (l < 2u) {
        uint r = r0 + l, b = p.id * (2u * FE + 2048u) + r;
        float g = acc[l] * rs[b], u = acc[l + 2u] * rs[b + FE];
        // row r holds neuron j; the one-token products want the even, then
        // the odd neurons of every 32
        uint o = r & 63u;
        uint j = (r & ~63u) + (o < 32u ? 2u * o : 2u * (o - 32u) + 1u);
        h[z * FE + (j & ~31u) + (j & 31u) / 2u + (j & 1u) * 16u] = float16_t(g / (1.0 + exp(-g)) * u);
    }
}
