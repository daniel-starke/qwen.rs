#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// Ternary GEMV for 8 positions on cooperative matrices whose fragments the
// lanes fill themselves (`matbench tern`, FMT 6). It relies on the driver's
// int8 layouts (`matbench shapes`): lane l holds A (16 x 32) rows l / 4 and
// l / 4 + 8 at columns 4 g ..+3 and 16 + 4 g ..+3 (g = l % 4), and B (32 x 8)
// column l / 4 at the same rows.
//
// The 8 products of a block of 256 (m = 0..7) pair column c of A with x
// element 64 g + 8 m + (c % 4) + 4 (c >= 16): x keeps its order, a lane reads
// its 64 bytes of a position once a block, and the weights are stored in
// that order. Weights: per 16 rows, block and half h, a uvec4 a lane: bytes
// q = 0..15 are A's elements in fragment order, bits 2 j of each the 2-bit
// code (0..2 for -1..1) of product m = 4 h + j. The codes' offset leaves the
// block's sum of x: it is subtracted per block.
//
// The SG subgroups of a workgroup take the same 16 rows and consecutive
// blocks of K, UN blocks a step; their f32 sums are joined in subgroup order.
// Grid: x = rows / 16.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint UN = 1;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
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
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB>

const uint NB = K / 256u, SG = gl_WorkGroupSize.x / 32u;
shared float red[SG * 128u];

void main() {
    uint g = gl_SubgroupID, l = gl_SubgroupInvocationID;
    uint rt = gl_WorkGroupID.x, r0 = rt * 16u;
    uint b0 = g * NB / SG, b1 = (g + 1u) * NB / SG;
    // this lane's 64 bytes of a block: position l / 4, from 64 (l % 4)
    uint xb = ((l / 4u) * K + (l % 4u) * 64u) / 16u;
    FAC acc = FAC(0.0);
    // UN blocks a step: all their loads go out before the first product
    for (uint b = b0; b < b1; b += UN) {
        uvec4 xv[UN][4], wv[UN][2];
        [[unroll]] for (uint u = 0u; u < UN; u++) {
            uint bu = min(b + u, NB - 1u);
            [[unroll]] for (uint n = 0u; n < 4u; n++) { xv[u][n] = x[xb + bu * 16u + n]; }
            [[unroll]] for (uint h = 0u; h < 2u; h++) { wv[u][h] = w[((rt * NB + bu) * 2u + h) * 32u + l]; }
        }
        [[unroll]] for (uint u = 0u; u < UN; u++) {
            if (b + u < b1) {
                IAC s = IAC(0);
                [[unroll]] for (uint m = 0u; m < 8u; m++) {
                    uint h = m / 4u, j = m % 4u;
                    AM a;
                    // a word's four codes at once; then each byte is an element
                    uvec4 t = (wv[u][h] >> (2u * j)) & 0x03030303u;
                    [[unroll]] for (uint q = 0u; q < 16u; q++) { a[q] = uint8_t(t[q / 4u] >> (8u * (q % 4u))); }
                    BM bx;
                    [[unroll]] for (uint q = 0u; q < 8u; q++) {
                        uint wd = xv[u][m / 2u][(m % 2u) * 2u + q / 4u];
                        bx[q] = int8_t(wd >> (8u * (q % 4u)));
                    }
                    s = coopMatMulAdd(a, bx, s);
                }
                IAC xsum;
                // stride 0: every row is the 8 positions' block sums
                coopMatLoad(xsum, xs, (b + u) * 8u, 0u, RM);
                FAC sc;
                coopMatLoad(sc, d, (b + u) * rows + r0, 0u, CM);
                acc = acc + FAC(s - xsum) * sc;
            }
        }
    }
    coopMatStore(acc, red, g * 128u, 16u, CM);
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < 128u; t += gl_WorkGroupSize.x) {
        float v = 0.0;
        [[unroll]] for (uint n = 0u; n < SG; n++) { v += red[n * 128u + t]; }
        uint p = t / 16u, r = t % 16u;
        y[p * rows + r0 + r] = v * ts[p];
    }
}
