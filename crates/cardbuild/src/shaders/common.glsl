// What the kernels of the build on the card share. They compute in f32 and take every
// buffer as an address in the push constants. A grid counts workgroups in x and y, since one
// dimension ends at 65535.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require

layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F1 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U1 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer S1 { uint16_t v[]; };

#define EPS 1e-6
// the workgroup's number, the invocation's place in it
#define GROUP (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x)
#define LANE (gl_SubgroupID * 32u + gl_SubgroupInvocationID)

float bf16(uint16_t v) { return uintBitsToFloat(uint(v) << 16); }
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x / (1.0 + exp(-x)); }
