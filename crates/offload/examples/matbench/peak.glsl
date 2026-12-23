#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// Multiply-add ceiling without memory traffic (`matbench peak`):
// -DCMI int8 cooperative matrices, -DCMF f16 ones with f32 sums (-DHSUM: f16 ones), else dp4a. A loop step
// (distinct operands, so that none is computed once for several) is 32 products of 16 x 16 x KS a
// subgroup, enough that changing the operands costs nothing, or 32 dp4a a thread.
layout(local_size_x = 128) in;
layout(set = 0, binding = 2, std430) buffer Y { int y[]; };
layout(push_constant) uniform Pc { uint n; };
#ifdef CMI
#define KS 32
#define WT int8_t
#define CT int
#else
#define KS 16
#define WT float16_t
#ifdef HSUM
#define CT float16_t
#else
#define CT float
#endif
#endif
void main() {
    uint t = gl_GlobalInvocationID.x;
    int seed = y[t & 1023u];
#if defined(CMI) || defined(CMF)
    coopmat<WT, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> a[2];
    coopmat<WT, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB> b[4];
    coopmat<CT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c[8];
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        for (uint i = 0u; i < a[j].length(); i++) { a[j][i] = WT((seed * int(j + 3u) + int(i)) & 7); }
    }
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        for (uint i = 0u; i < b[j].length(); i++) { b[j][i] = WT((seed * int(j + 5u) + int(i)) & 3); }
    }
    [[unroll]] for (uint j = 0u; j < 8u; j++) { c[j] = coopmat<CT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(CT(seed + int(j))); }
    for (uint i = 0u; i < n; i++) {
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            [[unroll]] for (uint j = 0u; j < 8u; j++) { c[j] = coopMatMulAdd(a[(j + r) & 1u], b[((j >> 1u) + r) & 3u], c[j]); }
        }
        a[0] = a[0] + a[1];
        a[1] = a[1] + a[0];
        [[unroll]] for (uint j = 0u; j < 4u; j++) { b[j] = b[j] + b[(j + 1u) & 3u]; }
    }
    float s = 0.0;
    // (every element: the compiler drops the half of a product that nobody reads)
    [[unroll]] for (uint j = 0u; j < 8u; j++) { [[unroll]] for (uint e = 0u; e < 8u; e++) { s += float(c[j][e]); } }
    if (s == 1.25) { y[t] = 1; }
#else
    int a[4], b[4], c[16];
    for (uint i = 0u; i < 4u; i++) { a[i] = seed * int(i + 3u); b[i] = seed ^ int(i * 77u); }
    for (uint i = 0u; i < 16u; i++) { c[i] = seed + int(i); }
    for (uint i = 0u; i < n; i++) {
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            [[unroll]] for (uint j = 0u; j < 16u; j++) {
                c[j] = dotPacked4x8AccSatEXT(a[j & 3u], b[j >> 2u], c[j]);
            }
            [[unroll]] for (uint j = 0u; j < 4u; j++) { a[j] += c[j * 5u]; }
        }
    }
    int s = 0;
    for (uint i = 0u; i < 16u; i++) { s ^= c[i]; }
    if (s == 123456789) { y[t] = 1; }
#endif
}
