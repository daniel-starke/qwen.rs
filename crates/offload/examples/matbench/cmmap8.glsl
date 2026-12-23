#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#pragma use_vulkan_memory_model
// Which elements of the int8 16 x 32 A (row-major) and 32 x 8 B (column-major)
// matrices each lane holds (`matbench shapes`): lo / hi are the low and high
// bytes of every element's index; o[lane][i] = index of its i-th element,
// A's 16 then B's 8.
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) readonly buffer L { uint8_t lo[]; };
layout(set = 0, binding = 1, std430) readonly buffer H { uint8_t hi[]; };
layout(set = 0, binding = 2, std430) writeonly buffer O { uint o[]; };
void main() {
    uint l = gl_SubgroupInvocationID;
    coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA> al, ah;
    coopMatLoad(al, lo, 0u, 32u, gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(ah, hi, 0u, 32u, gl_CooperativeMatrixLayoutRowMajor);
    for (uint i = 0u; i < 16u; i++) { o[l * 24u + i] = uint(al[i]) + 256u * uint(ah[i]); }
    coopmat<uint8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB> bl, bh;
    coopMatLoad(bl, lo, 0u, 32u, gl_CooperativeMatrixLayoutColumnMajor);
    coopMatLoad(bh, hi, 0u, 32u, gl_CooperativeMatrixLayoutColumnMajor);
    for (uint i = 0u; i < 8u; i++) { o[l * 24u + 16u + i] = uint(bl[i]) + 256u * uint(bh[i]); }
}
