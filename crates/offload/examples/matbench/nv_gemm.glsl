#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_GOOGLE_include_directive : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// `nv_gemv.glsl`'s products with f16 activations for a piece, on f16 cooperative matrices. A block's scale
// cuts a sum of integers short after 16 weights, so the weights become f16 with their scales in them.
// A subgroup computes 16 BR rows x 16 BT positions; the workgroup's four share the activations, which
// go through shared memory a step of 64 elements ahead. With SUM a step's products are summed in f16.
// Grid: x = rows / (64 BR), y = positions / (16 BT).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 6656;
layout(constant_id = 1) const uint BR = 4;
layout(constant_id = 2) const uint BT = 4;
layout(constant_id = 3) const bool SUM = false;
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer S1 { uint16_t v[]; };
layout(push_constant) uniform Pc { S1 w; Bytes s; U4 x; F1 ts; F1 y; uint rows; float g; };

// 16 bytes of a step's activations; from one tile to the next (with a gap, for the stores' banks)
const uint NX = 128u * BT, TS = 34u, NS = 4u * BT * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT positions][8] go
#define TO(i) ((((i) >> 7u) * 4u + (((i) & 7u) >> 1u)) * TS + (((i) >> 3u) & 15u) * 2u + ((i) & 1u))

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

uvec4 src(uint t0, uint i, uint k) { return x.v[((t0 + (i >> 3u)) * K + k) / 8u + (i & 7u)]; }

// the codes in bits 0 to 3 and 8 to 11
f16vec2 pair16(uint c) {
    uint z = (c & 15u) | ((c & 0xF00u) << 8u);
    return unpackFloat2x16(((z & 0x00070007u) << 9u) | ((z & 0x00080008u) << 12u));
}

void main() {
    uint r0 = (gl_WorkGroupID.x * 4u + gl_SubgroupID) * 16u * BR, t0 = gl_WorkGroupID.y * 16u * BT;
    uint l = gl_LocalInvocationIndex, n = gl_SubgroupInvocationID;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0.0); }
    [[unroll]] for (uint m = 0u; m < BT; m++) { xs[TO(l + m * 128u)] = src(t0, l + m * 128u, 0u); }
    barrier();
    for (uint k = 0u; k < K; k += 64u) {
        uint now = (k & 64u) != 0u ? NS : 0u, next = NS - now, kn = min(k + 64u, K - 64u);
        uvec4 ahead[BT];
        [[unroll]] for (uint m = 0u; m < BT; m++) { ahead[m] = src(t0, l + m * 128u, kn); }
        HAC part[BR * BT];
        [[unroll]] for (uint i = 0u; i < BR * BT; i++) { part[i] = HAC(0.0); }
        [[unroll]] for (uint u = 0u; u < 2u; u++) {
            // a lane has of a 16 x 16 matrix the rows n / 4 and 8 further, and of each the columns
            // 2 (n % 4), the next one, and both 8 further (`matbench shapes`)
            AM a[2u * BR];
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                [[unroll]] for (uint h = 0u; h < 2u; h++) {
                    uint r = r0 + i * 16u + n / 4u + 8u * h, at = (r * K + k) / 4u + 8u * u + n % 4u;
                    uint c0 = uint(w.v[at]), c1 = uint(w.v[at + 4u]);
                    [[unroll]] for (uint b = 0u; b < 2u; b++) {
                        uint c = uint(s.v[((r / 16u) * (K / 16u) + k / 16u + 2u * u + b) * 16u + (r & 15u)]);
                        // (64 times the scale; the codes' f16 are 2^-14 of their values)
                        float16_t f = uint16BitsToFloat16(uint16_t((c << 7u) + (14u << 10u)));
                        f16vec2 e = pair16(c0 >> (4u * b)) * f, o = pair16(c1 >> (4u * b)) * f;
                        a[i * 2u + b][h * 4u] = e.x;
                        a[i * 2u + b][h * 4u + 1u] = e.y;
                        a[i * 2u + b][h * 4u + 2u] = o.x;
                        a[i * 2u + b][h * 4u + 3u] = o.y;
                    }
                }
            }
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                [[unroll]] for (uint b = 0u; b < 2u; b++) {
                    BM q;
                    coopMatLoad(q, xs, now + (j * 4u + 2u * u + b) * TS, 2u, CM);
                    [[unroll]] for (uint i = 0u; i < BR; i++) {
                        if (SUM) {
                            part[i * BT + j] = coopMatMulAdd(a[i * 2u + b], q, part[i * BT + j]);
                        } else {
                            acc[i * BT + j] = coopMatMulAdd(a[i * 2u + b], q, acc[i * BT + j]);
                        }
                    }
                }
            }
        }
        if (SUM) {
            [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = acc[i] + ACC(part[i]); }
        }
        // (nobody reads that half before the barrier)
        [[unroll]] for (uint m = 0u; m < BT; m++) { xs[next + TO(l + m * 128u)] = ahead[m]; }
        barrier();
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        ACC st;
        // stride 0: every row is the 16 positions' scales
        coopMatLoad(st, ts.v, t0 + j * 16u, 0u, RM);
        st = st * (g * 256.0);
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            coopMatStore(acc[i * BT + j] * st, y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM);
        }
    }
}
