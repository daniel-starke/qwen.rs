#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// Down of one token's 8 experts and their weighted sum (`matbench token`).
// A row of one expert is only 256 bytes, half of what a subgroup loads at
// once, so a subgroup takes 4 rows of all 8 experts: the lanes always work,
// and the sum over the experts costs nothing more.
// Grid: x = 2048 / (4 SG).
#define FE 512u
layout(local_size_x_id = 0) in;
struct Pick { uvec2 at; uint id; float w; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Expert { uvec4 w[]; };
layout(set = 0, binding = 0, std430) readonly buffer H { f16vec4 h[]; };
layout(set = 0, binding = 1, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 2, std430) readonly buffer Pk { Pick pick[]; };
layout(set = 0, binding = 3, std430) writeonly buffer Y { float y[]; };
layout(push_constant) uniform Pc { uint layer; };

f16vec4 lo(uint v) { return f16vec4(unpack8(int((v << 4u) & 0xF0F0F0F0u)) >> int8_t(4)); }
f16vec4 hi(uint v) { return f16vec4(unpack8(int(v & 0xF0F0F0F0u)) >> int8_t(4)); }

void main() {
    uint l = gl_SubgroupInvocationID;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    vec4 acc = vec4(0.0);
    [[unroll]] for (uint i = l; i < 128u; i += 32u) {
        uint z = i / 16u;
        Pick p = pick[layer * 8u + z];
        Expert e = Expert(p.at);
        f16vec4 xe[4], xo[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) { xe[j] = h[8u * i + j]; xo[j] = h[8u * i + 4u + j]; }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            uint at = 2u * FE * 64u + (r0 + r) * 16u + (i & 15u);
            uvec4 q = e.w[at];
            f16vec4 a = lo(q.x) * xe[0];
            [[unroll]] for (uint j = 1u; j < 4u; j++) { a = fma(lo(q[j]), xe[j], a); }
            [[unroll]] for (uint j = 0u; j < 4u; j++) { a = fma(hi(q[j]), xo[j], a); }
            acc[r] += (float(a.x) + float(a.y) + float(a.z) + float(a.w))
                * p.w * rs[p.id * (2u * FE + 2048u) + 2u * FE + r0 + r];
        }
    }
    acc = subgroupAdd(acc);
    if (l < 4u) { y[r0 + l] = acc[l]; }
}
