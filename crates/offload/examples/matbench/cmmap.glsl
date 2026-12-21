#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#pragma use_vulkan_memory_model
// Which elements of a 16 x 16 f16 matrix each lane holds (`matbench shapes`):
// o[lane][i] = 16 row + column of its i-th one.
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) readonly buffer X { float x[]; };
layout(set = 0, binding = 1, std430) writeonly buffer O { uint o[]; };
void main() {
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> f;
    coopMatLoad(f, x, 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a =
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>(f);
    for (uint i = 0u; i < 8u; i++) { o[gl_SubgroupInvocationID * 8u + i] = uint(a[i]); }
}
