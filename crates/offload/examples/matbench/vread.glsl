#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_vote : require
// Pure read of a buffer (`matbench vread`): every workgroup reads STEP
// consecutive uvec4 per pass, `n` passes `stride` uvec4 apart, and writes
// one sum.
layout(local_size_x = 256) in;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Y { uint y[]; };
layout(push_constant) uniform Pc { uint n; uint stride; uint groups; };
void main() {
    uint b = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;
    uvec4 s = uvec4(0u);
    for (uint i = 0u; i < n; i++) { s += w[b + i * stride]; }
    uint v = subgroupAdd(s.x ^ s.y ^ s.z ^ s.w);
    if (subgroupElect()) { y[gl_WorkGroupID.x * 8u + gl_SubgroupID] = v; }
}
