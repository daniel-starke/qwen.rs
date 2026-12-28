// What the kernels of the dense layers share. They take every buffer as an
// address in the push constants, and rows of `n` positions.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F1 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer H4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer H2 { f16vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer H1 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U1 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B1 { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2U { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Bytes { uint8_t v[]; };

// streams, the norms' epsilon
#define HC 4u
#ifndef EPS
#define EPS 1e-6
#endif

// the invocation's place in its workgroup, its lanes in subgroup order
#define LANE (gl_SubgroupID * 32u + gl_SubgroupInvocationID)

// s + a . b, rounded the same wherever it stands. The compiler orders and fuses
// the sums of a plain dot() by what is around them, and then the same position
// had other results in a call of another size.
float add_dot(float s, vec4 a, vec4 b) {
    precise float r = fma(a.x, b.x, s);
    r = fma(a.y, b.y, r);
    r = fma(a.z, b.z, r);
    r = fma(a.w, b.w, r);
    return r;
}
