#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// Ternary GEMV for 8 positions on cooperative matrices (`matbench tern`,
// FMT 4): BR tiles of 16 rows x 8 positions a subgroup, int8 products summed in int32 per
// block of 256, then scaled into f32 in block order.
//
// Weights: 2-bit codes 0..2 for -1..1; a row's 128 elements are 32 bytes,
// bits 2j of byte c are element 32 j + c. One uint8 16 x 32 matrix thus gives
// four int8 matrices (j = 0..3) for 32 consecutive elements each, and the
// activations need no reordering. The codes' offset leaves the block's sum
// of x in every product: it is subtracted per block.
//
// -DSH: the codes are decoded as words (four bytes an operation) into
// shared memory and loaded from there, else element by element.
//
// The SG subgroups of a workgroup take the same 16 rows and consecutive
// blocks of K; their f32 sums are joined in subgroup order.
// Grid: x = rows / (16 BR).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint BR = 1;
#ifdef SH
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
#else
// 16 x 32 bytes a load: rows of two uvec4
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
#endif
// scales [K / 256][rows]
layout(set = 0, binding = 1, std430) readonly buffer D { float d[]; };
// int8 activations [8][K]
layout(set = 0, binding = 2, std430) readonly buffer X { uvec4 x[]; };
// block sums of x [K / 256][8]
layout(set = 0, binding = 3, std430) readonly buffer Xs { int xs[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 5, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define UA coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB>

const uint NB = K / 256u, SG = gl_WorkGroupSize.x / 32u;
shared float red[SG * BR * 128u];
#ifdef SH
// a subgroup's decoded codes: [BR][4 j][16 rows][8 words + 4 apart]
const uint RS = 12u;
shared uint dec[SG * BR * 64u * RS];
#endif

void main() {
    uint g = gl_SubgroupID;
    uint r0 = gl_WorkGroupID.x * 16u * BR;
    uint b0 = g * NB / SG, b1 = (g + 1u) * NB / SG;
    // a row's codes: K / 4 bytes
    uint wb = r0 * (K / 4u);
    FAC acc[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i] = FAC(0.0); }
    for (uint b = b0; b < b1; b++) {
        IAC s[BR];
        [[unroll]] for (uint i = 0u; i < BR; i++) { s[i] = IAC(0); }
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uint k = b * 256u + h * 128u;
#ifdef SH
            // lane l: row l / 2, words 4 (l % 2) ..+3 of the row's 8
            uint l = gl_SubgroupInvocationID, rw = l / 2u, w0 = (l % 2u) * 4u;
            uint sb = g * BR * 64u * RS;
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                uvec4 v = w[(wb + (i * 16u + rw) * (K / 4u) + k / 4u) / 16u + w0 / 4u];
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    [[unroll]] for (uint n = 0u; n < 4u; n++) {
                        dec[sb + ((i * 4u + j) * 16u + rw) * RS + w0 + n] = (v[n] >> (2u * j)) & 0x03030303u;
                    }
                }
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                BM bx;
                coopMatLoad(bx, x, (k + 32u * j) / 16u, K / 16u, CM);
                [[unroll]] for (uint i = 0u; i < BR; i++) {
                    AM a;
                    coopMatLoad(a, dec, sb + (i * 4u + j) * 16u * RS, RS, RM);
                    s[i] = coopMatMulAdd(a, bx, s[i]);
                }
            }
            subgroupBarrier();
#else
            UA c[BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatLoad(c[i], w, (wb + i * 16u * (K / 4u) + k / 4u) / 16u, K / 64u, RM); }
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                BM bx;
                coopMatLoad(bx, x, (k + 32u * j) / 16u, K / 16u, CM);
                [[unroll]] for (uint i = 0u; i < BR; i++) {
                    AM a;
                    [[unroll]] for (uint q = 0u; q < a.length(); q++) { a[q] = uint8_t((uint(c[i][q]) >> (2u * j)) & 3u); }
                    s[i] = coopMatMulAdd(a, bx, s[i]);
                }
            }
#endif
        }
        IAC xsum;
        // stride 0: every row is the 8 positions' block sums
        coopMatLoad(xsum, xs, b * 8u, 0u, RM);
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            FAC sc;
            coopMatLoad(sc, d, b * rows + r0 + i * 16u, 0u, CM);
            acc[i] = acc[i] + FAC(s[i] - xsum) * sc;
        }
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatStore(acc[i], red, (g * BR + i) * 128u, 16u, CM); }
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < BR * 128u; t += gl_WorkGroupSize.x) {
        uint i = t / 128u, e = t % 128u;
        float v = 0.0;
        [[unroll]] for (uint n = 0u; n < SG; n++) { v += red[(n * BR + i) * 128u + e]; }
        uint p = e / 16u, r = e % 16u;
        y[p * rows + r0 + i * 16u + r] = v * ts[p];
    }
}
