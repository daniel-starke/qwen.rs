#version 450
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// A checksum of every expert, read where the table says it is:
// the sum of word[i] * (2 i + 1). Grid: x = experts from `first` on.
//   glslc -fshader-stage=compute -O --target-env=vulkan1.3 sum.glsl -o sum.spv
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Expert { uvec4 w[]; };
layout(set = 0, binding = 0, std430) readonly buffer At { uvec2 at[]; };
layout(set = 0, binding = 1, std430) writeonly buffer S { uint s[]; };
layout(push_constant) uniform Pc { uint first, quads; };
shared uint total;

void main() {
    uint e = first + gl_WorkGroupID.x;
    Expert x = Expert(at[e]);
    if (gl_LocalInvocationID.x == 0u) { total = 0u; }
    barrier();
    uint a = 0u;
    for (uint i = gl_LocalInvocationID.x; i < quads; i += 256u) {
        uvec4 w = x.w[i];
        a += w.x * (8u * i + 1u) + w.y * (8u * i + 3u) + w.z * (8u * i + 5u) + w.w * (8u * i + 7u);
    }
    a = subgroupAdd(a);
    if (subgroupElect()) { atomicAdd(total, a); }
    barrier();
    if (gl_LocalInvocationID.x == 0u) { s[e] = total; }
}
