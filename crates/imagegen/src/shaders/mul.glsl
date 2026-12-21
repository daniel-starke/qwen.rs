#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
#ifdef TC
#include "../../../chat/src/shaders/trellis.glsl"
#endif
// A dense matrix times f16 activations, sums in f32: y[t][r] = sum_k w[r][k] x[t][k].
//   (none) f16 weights [rows][K]
//   -DTC   weights in the trellis code (`cardbuild::qwen4::trellis`), [rows][K / 2] bytes, a
//          scale per row in `rs`. Every row is a group of its own, so its chains' last bytes
//          follow themselves. Of 32 elements a byte e < 16 has e and e + 16.
//   -DTWO  with TC: a second code of the same form, whose levels are added times the row's `r2`
// The workgroup's subgroups take 16 BR consecutive rows each of the same 16 BT positions and share
// their activations, which go through shared memory a step of 64 elements ahead. Positions up
// to the next multiple of 16 BT are read and written. 128 invocations.
// Grid: x = rows / (16 BR subgroups), y = positions / (16 BT).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint BR = 4;
layout(constant_id = 2) const uint BT = 4;
layout(push_constant) uniform Pc { B1 w; F1 rs; H1 x; F1 y; uint rows; uint none; B1 w2; F1 r2; };
#ifdef TWO
#define NS 2u
#else
#define NS 1u
#endif
// [2 steps][16 BT positions][64 elements]
const uint NX = 16u * BT * 8u;
shared uvec4 xs[2u * NX];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define IM coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define UM coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>

void main() {
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 16u * BR;
    uint t0 = gl_WorkGroupID.y * 16u * BT;
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0.0); }
    U4 xv = U4(uvec2(x));
    uint l = gl_LocalInvocationIndex;
#define SRC(i, k) xv.v[((t0 + ((i) >> 3u)) * K + (k)) / 8u + ((i) & 7u)]
    [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[l + m * 128u] = SRC(l + m * 128u, 0u); }
#ifdef TC
    Bytes wv = Bytes(uvec2(w));
    UM now[BR * 2u * NS];
#ifdef TWO
    Bytes wz = Bytes(uvec2(w2));
    AM rt[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> f;
        // stride 0: every column is the 16 rows' ratios
        coopMatLoad(f, r2.v, r0 + i * 16u, 0u, CM);
        rt[i] = AM(f);
    }
#endif
    [[unroll]] for (uint i = 0u; i < BR * 2u; i++) {
        uint ba = (r0 + (i >> 1u) * 16u) * (K / 2u) + (i & 1u) * 16u;
        coopMatLoad(now[i], wv.v, ba, K / 2u, RM);
#ifdef TWO
        coopMatLoad(now[BR * 2u + i], wz.v, ba, K / 2u, RM);
#endif
    }
#else
    H1 wv = H1(uvec2(w));
#endif
    barrier();
    for (uint k = 0u; k < K; k += 64u) {
        uint at = (k & 64u) * (NX / 64u), next = NX - at, kn = min(k + 64u, K - 64u);
        uvec4 ahead[NX / 128u];
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { ahead[m] = SRC(l + m * 128u, kn); }
        [[unroll]] for (uint u = 0u; u < 2u; u++) {
            BM lo[BT], hi[BT];
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                coopMatLoad(lo[j], xs, at + j * 128u + u * 4u, 8u, CM);
                coopMatLoad(hi[j], xs, at + j * 128u + u * 4u + 2u, 8u, CM);
            }
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                AM a, b;
#ifdef TC
                UM nx = now[i * 2u + u];
                if (k + 64u < K) { coopMatLoad(nx, wv.v, (r0 + i * 16u) * (K / 2u) + k / 2u + 32u + u * 16u, K / 2u, RM); }
                IM p, q;
                [[unroll]] for (uint e = 0u; e < nx.length(); e++) {
                    uint v = pair(uint(now[i * 2u + u][e]) | (uint(nx[e]) << 8u));
                    p[e] = int8_t(v);
                    q[e] = int8_t(v >> 16u);
                }
                now[i * 2u + u] = nx;
                a = AM(p);
                b = AM(q);
#ifdef TWO
                const uint z = BR * 2u + i * 2u + u;
                nx = now[z];
                if (k + 64u < K) { coopMatLoad(nx, wz.v, (r0 + i * 16u) * (K / 2u) + k / 2u + 32u + u * 16u, K / 2u, RM); }
                [[unroll]] for (uint e = 0u; e < nx.length(); e++) {
                    uint v = pair(uint(now[z][e]) | (uint(nx[e]) << 8u));
                    p[e] = int8_t(v);
                    q[e] = int8_t(v >> 16u);
                }
                now[z] = nx;
                a = a + AM(p) * rt[i];
                b = b + AM(q) * rt[i];
#endif
#else
                uint wa = (r0 + i * 16u) * K + k + u * 32u;
                coopMatLoad(a, wv.v, wa, K, RM);
                coopMatLoad(b, wv.v, wa + 16u, K, RM);
#endif
                [[unroll]] for (uint j = 0u; j < BT; j++) {
                    acc[i * BT + j] = coopMatMulAdd(a, lo[j], acc[i * BT + j]);
                    acc[i * BT + j] = coopMatMulAdd(b, hi[j], acc[i * BT + j]);
                }
            }
        }
        barrier();
        [[unroll]] for (uint m = 0u; m < NX / 128u; m++) { xs[next + l + m * 128u] = ahead[m]; }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) {
#ifdef TC
        ACC s;
        // stride 0: every column is the 16 rows' scales
        coopMatLoad(s, rs.v, r0 + i * 16u, 0u, CM);
#endif
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            ACC o = acc[i * BT + j];
#ifdef TC
            o = o * s;
#endif
            coopMatStore(o, y.v, (t0 + j * 16u) * rows + r0 + i * 16u, rows, CM);
        }
    }
}
