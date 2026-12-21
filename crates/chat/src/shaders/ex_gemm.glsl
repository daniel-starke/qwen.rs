#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
#ifdef TC
#include "trellis.glsl"
#endif
// The routed experts' products of a piece, weights of 4 bits and int8 activations
// with a scale per row, 4 x BT blocks of 16 rows x 16 positions a subgroup.
//   -DGU  gate and up with SwiGLU between: h = silu(gate x) (up x). A subgroup
//         computes 32 gate rows and the same 32 up rows. They are stored in the
//         order down wants its activation, so h needs no reordering.
//   else  down: d = down h
//   -DTC  weights in the code of `trellis.glsl`, else int4
// Of every 64 elements an activation row has the even ones first.
// A tile is (expert, first activation row); its 16 BT rows are one expert's. An expert
// whose address is 0 is another round's.
// Grid: x = rows of a half / (32 SG) or 2048 / (64 SG), y = tiles. The subgroups of a
// workgroup take the tile's activations from shared memory, 64 elements of each
// row a step, loaded while the step before computes. 128 invocations.
#define D W
#ifdef GU
#define K D
#else
#define K FE
#endif
#define KS 32
layout(local_size_x_id = 1) in;
layout(constant_id = 0) const uint BT = 4;
layout(push_constant) uniform Pc { Table tab; F1 rs; V2U tiles; B1 x; F1 ts; H1 o; };
// two steps' activations, 16 bytes each: [16 BT rows][64 elements]
shared uvec4 xs[2u * 256u];

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

#ifdef TC
#ifdef GU
// the row that follows `r` in its group, or `r`, the last one
uint follow(uint r) { return (r & 16u) == 0u ? r + 16u : r < FE ? r - 16u + FE : r; }
#else
uint follow(uint r) { return (r & 240u) == 240u ? r : r + 16u; }
#endif
#endif

FAC scaled(ACC a, uint row, uint t) {
    FAC s;
    // stride 0: every column is the 16 rows' scales
    coopMatLoad(s, rs.v, row, 0u, CM);
    FAC f = FAC(a) * s;
    coopMatLoad(s, ts.v, t, 0u, RM);
    return f * s;
}

void main() {
    uvec2 tl = tiles.v[gl_WorkGroupID.y];
    uint e = tl.x, t0 = tl.y, x0 = t0 * K;
    if (tab.at[e] == uvec2(0u)) { return; }
    Bytes ex = Bytes(tab.at[e]);
    uint g = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;
#ifdef GU
    uint r0 = g * 32u, wb = 0u, sb = e * SCALES;
#define ROW(i) (r0 + ((i) & 1u) * 16u + ((i) >> 1u) * FE)
#else
    uint r0 = g * 64u, wb = 2u * FE * (D / 2u), sb = e * SCALES + 2u * FE;
#define ROW(i) (r0 + (i) * 16u)
#endif
    ACC acc[4u * BT];
    [[unroll]] for (uint i = 0u; i < 4u * BT; i++) { acc[i] = ACC(0); }
#ifdef TC
    // the codes of this step and of the next one
    coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> now[4], nx;
    [[unroll]] for (uint i = 0u; i < 4u; i++) { coopMatLoad(now[i], ex.v, wb + ROW(i) * (K / 2u), K / 2u, RM); }
#endif
    // invocation `l` loads the 16 bytes `l` and `l` + 128 of a step
    U4 xv = U4(x);
    uint l = gl_LocalInvocationIndex;
    [[unroll]] for (uint m = 0u; m < 2u; m++) {
        uint i = l + m * 128u;
        if (i < 64u * BT) { xs[i] = xv.v[(x0 + (i >> 2u) * K) / 16u + (i & 3u)]; }
    }
    barrier();
    for (uint k = 0u; k < K; k += 2u * KS) {
        uint now_at = (k & 64u) * 4u, next_at = 256u - now_at;
        // the next step's, or this one's again after the last
        uint kn = min(k + 2u * KS, K - 2u * KS);
        uvec4 ahead[2];
        [[unroll]] for (uint m = 0u; m < 2u; m++) {
            uint i = l + m * 128u;
            if (i < 64u * BT) { ahead[m] = xv.v[(x0 + (i >> 2u) * K + kn) / 16u + (i & 3u)]; }
        }
        BM be[BT], bo[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], xs, now_at + j * 64u, 4u, CM);
            coopMatLoad(bo[j], xs, now_at + j * 64u + 2u, 4u, CM);
        }
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            AM lo, hi;
#ifdef TC
            // where what follows starts in the row, or the group's next row
            uint r = ROW(i), at = k / 2u + KS;
            if (at == K / 2u) {
                r = follow(r);
                at = r == ROW(i) ? k / 2u : 0u;
            }
            coopMatLoad(nx, ex.v, wb + r * (K / 2u) + at, K / 2u, RM);
            [[unroll]] for (uint q = 0u; q < nx.length(); q++) {
                uint b = pair(uint(now[i][q]) | (uint(nx[q]) << 8u));
                lo[q] = int8_t(b);
                hi[q] = int8_t(b >> 16u);
            }
            now[i] = nx;
#else
            coopmat<uint8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA> b;
            coopMatLoad(b, ex.v, wb + ROW(i) * (K / 2u) + k / 2u, K / 2u, RM);
            [[unroll]] for (uint q = 0u; q < b.length(); q++) {
                int v = int(uint(b[q]) << 24u);
                lo[q] = int8_t((v << 4) >> 28);
                hi[q] = int8_t(v >> 28);
            }
#endif
            [[unroll]] for (uint j = 0u; j < BT; j++) {
                acc[i * BT + j] = coopMatMulAdd(lo, be[j], acc[i * BT + j]);
                acc[i * BT + j] = coopMatMulAdd(hi, bo[j], acc[i * BT + j]);
            }
        }
        [[unroll]] for (uint m = 0u; m < 2u; m++) {
            uint i = l + m * 128u;
            if (i < 64u * BT) { xs[next_at + i] = ahead[m]; }
        }
        barrier();
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint t = t0 + j * 16u;
#ifdef GU
        [[unroll]] for (uint i = 0u; i < 2u; i++) {
            FAC a = scaled(acc[i * BT + j], sb + ROW(i), t);
            FAC u = scaled(acc[(i + 2u) * BT + j], sb + ROW(i + 2u), t);
            [[unroll]] for (uint q = 0u; q < a.length(); q++) {
                a[q] = a[q] / (1.0 + exp(-a[q])) * u[q];
            }
            coopMatStore(HAC(a), o.v, t * FE + ROW(i), FE, CM);
        }
#else
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            coopMatStore(HAC(scaled(acc[i * BT + j], sb + ROW(i), t)), o.v, t * D + ROW(i), D, CM);
        }
#endif
    }
}
