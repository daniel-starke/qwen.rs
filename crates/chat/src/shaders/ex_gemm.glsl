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
// with a scale per row, BR x BT blocks of 16 rows x 16 positions a subgroup.
//   -DGU  gate and up with SwiGLU between: h = silu(gate x) (up x). A subgroup
//         computes 8 BR gate rows and the same up rows. They are stored in the
//         order down wants its activation, so h needs no reordering.
//   else  down: d = down h
//   -DTC  weights in the code of `trellis.glsl`, else int4
// Of every 64 elements an activation row has the even ones first.
// A tile is (expert, first activation row); its 16 BT rows are one expert's. An expert
// whose address is 0 is another round's.
// Grid: x = rows of a half / (8 BR SG) or 2048 / (16 BR SG), y = tiles. The subgroups of a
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
layout(constant_id = 2) const uint BR = 4;
layout(push_constant) uniform Pc { Table tab; F1 rs; V2U tiles; B1 x; F1 ts; H1 o; };
// two steps' activations. A tile of 16 rows x 32 elements lies in one piece: the lanes that load it
// are in each other's way where its rows lie apart. 16 bytes from one tile to the next, of a step
const uint TS = 32u, NS = 2u * BT * TS;
shared uvec4 xs[2u * NS];
// where 16 bytes i = [16 BT rows][4] go
#define TO(i) ((((i) >> 6u) * 2u + (((i) & 3u) >> 1u)) * TS + (((i) >> 2u) & 15u) * 2u + ((i) & 1u))

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<int8_t, gl_ScopeSubgroup, 16, KS, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, KS, 16, gl_MatrixUseB>

#ifdef TC
#include "words.glsl"
#ifdef GU
// the row that follows `r` in its group, or `r`, the last one
uint follow(uint r) { return (r & 16u) == 0u ? r + 16u : r < FE ? r - 16u + FE : r; }
#else
uint follow(uint r) { return (r & 240u) == 240u ? r : r + 16u; }
#endif
#endif

#ifdef TC
// the first word of a lane's codes for step `s` of row `r`; behind the last step what follows in the chain
uint first(uint r, uint s) {
    if (s >= K / 64u) {
        uint f = follow(r);
        s = f == r ? K / 64u - 1u : s - K / 64u;
        r = f;
    }
    return (r + ROW_OF) * (K / 8u) + s * 8u + WORD_OF;
}
#define OWN(r, s) words(codes, wb / 4u + first(r, s), K / 8u)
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
    uint r0 = g * 8u * BR, wb = 0u, sb = e * SCALES;
#define HR (BR / 2u)
#define ROW(i) (r0 + ((i) % HR) * 16u + ((i) / HR) * FE)
#else
    uint r0 = g * 16u * BR, wb = 2u * FE * (D / 2u), sb = e * SCALES + 2u * FE;
#define ROW(i) (r0 + (i) * 16u)
#endif
    ACC acc[BR * BT];
    [[unroll]] for (uint i = 0u; i < BR * BT; i++) { acc[i] = ACC(0); }
#ifdef TC
    // the codes of this step and of the next one
    U1 codes = U1(tab.at[e]);
    uvec4 now[BR], nx[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) {
        now[i] = OWN(ROW(i), 0u);
        nx[i] = OWN(ROW(i), 1u);
    }
#endif
    // invocation `l` loads the 16 bytes `l`, `l` + 128, .. of a step
    U4 xv = U4(x);
    uint l = gl_LocalInvocationIndex;
    [[unroll]] for (uint m = 0u; m < 4u; m++) {
        uint i = l + m * 128u;
        if (i < 64u * BT) { xs[TO(i)] = xv.v[(x0 + (i >> 2u) * K) / 16u + (i & 3u)]; }
    }
    barrier();
    for (uint k = 0u; k < K; k += 2u * KS) {
        uint now_at = (k & 64u) != 0u ? NS : 0u, next_at = NS - now_at;
        // the next step's, or this one's again after the last
        uint kn = min(k + 2u * KS, K - 2u * KS);
        uvec4 ahead[4];
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * 128u;
            if (i < 64u * BT) { ahead[m] = xv.v[(x0 + (i >> 2u) * K + kn) / 16u + (i & 3u)]; }
        }
#ifdef TC
        // (a step ahead: else each one waits for its weights)
        uvec4 far[BR];
        [[unroll]] for (uint i = 0u; i < BR; i++) { far[i] = OWN(ROW(i), k / 64u + 2u); }
#endif
        BM be[BT], bo[BT];
        [[unroll]] for (uint j = 0u; j < BT; j++) {
            coopMatLoad(be[j], xs, now_at + j * 2u * TS, 2u, CM);
            coopMatLoad(bo[j], xs, now_at + (j * 2u + 1u) * TS, 2u, CM);
        }
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            AM lo, hi;
#ifdef TC
            uvec4 even, odd;
            levels(now[i], nx[i], even, odd);
            lo = made(even);
            hi = made(odd);
            now[i] = nx[i];
            nx[i] = far[i];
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
        [[unroll]] for (uint m = 0u; m < 4u; m++) {
            uint i = l + m * 128u;
            if (i < 64u * BT) { xs[next_at + TO(i)] = ahead[m]; }
        }
        barrier();
    }
    [[unroll]] for (uint j = 0u; j < BT; j++) {
        uint t = t0 + j * 16u;
#ifdef GU
        [[unroll]] for (uint i = 0u; i < HR; i++) {
            FAC a = scaled(acc[i * BT + j], sb + ROW(i), t);
            FAC u = scaled(acc[(i + HR) * BT + j], sb + ROW(i + HR), t);
            [[unroll]] for (uint q = 0u; q < a.length(); q++) {
                a[q] = a[q] / (1.0 + exp(-a[q])) * u[q];
            }
            coopMatStore(HAC(a), o.v, t * FE + ROW(i), FE, CM);
        }
#else
        [[unroll]] for (uint i = 0u; i < BR; i++) {
            coopMatStore(HAC(scaled(acc[i * BT + j], sb + ROW(i), t)), o.v, t * D + ROW(i), D, CM);
        }
#endif
    }
}
