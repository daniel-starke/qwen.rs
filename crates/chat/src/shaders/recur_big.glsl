#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
#include "recur_m.glsl"
// The recurrence of `recur.glsl` for a piece, over blocks of 16 positions, as matrices. K, Q and V are the rows of a
// block, S the state before it, `all` the product of the g up to each position, `end` of those behind it:
//   D = N (V - all K S),  O = all Q S + T D,  S = all(15) S + K^T (end D)
// with N and T from `recur_inv.glsl`. A subgroup has 16 of a head's 128 columns, which only mix with themselves, and
// keeps their state in registers as f32; what is multiplied is f16. All is computed transposed, a value column a row:
// a lane has the same elements of a sum and of a left factor, so nothing of these is exchanged.
// What a block needs goes through shared memory a block ahead: the four subgroups of a workgroup share all but the
// values, and a lane loads and stores whole vectors.
//   st [HV][128 columns][128] f32, x [n][32 + HV][128] f16, o [n][HV][128] f32
// Rows of `o` up to the next multiple of 16 are written.
// With WHOLE a sequence is all there is: the state is 0 before it and not kept, there is no `st`. With BACK time goes
// from the last position to the first (`recur_inv.glsl`): what is behind the end then comes first and changes nothing.
// Grid: x = 2 HV.
layout(local_size_x = 128) in;
#ifdef WHOLE
layout(constant_id = 0) const bool BACK = false;
layout(push_constant) uniform Pc { U4 x; H1 m; F1 o; uint n; };
// the block that comes as number `b`, the last position of one
#define TURN(b) (BACK ? blocks - 1u - (b) : (b))
#define LAST (BACK ? 0u : 15u)
#else
#define TURN(b) (b)
#define LAST 15u
layout(push_constant) uniform Pc { F1 st; U4 x; H1 m; F1 o; uint n; };
#endif

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// of the elements 0-7 of a matrix that a lane holds: the column, which is one of four
#define COL(e) ((gl_SubgroupInvocationID & 3u) * 2u + (((e) & 2u) << 2u) + ((e) & 1u))

// Of two blocks: keys, queries, the subgroups' values in tiles of 16 positions x 16 elements, then N and T by columns
const uint TS = 32u, VALUES = 16u * TS, SYS = 20u * TS, NS = 22u * TS;
shared uvec4 kq[2u * NS];
shared vec2 gs[2u * 16u];

uvec4 a[4], v1, m1;
vec2 g1;
void fetch(uint b, uint h, uint c) {
    uint i = LANE;
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = i + e * 128u, p = b * 16u + j % 256u / 16u;
        a[e] = p < n ? x.v[(p * (32u + HV) + h / (HV / 16u) + (j < 256u ? 16u : 0u)) * 16u + j % 16u] : uvec4(0u);
    }
    // (a lane's 16 bytes of the values' rows, 8 elements each of 64)
    uint p = b * 16u + i / 8u;
    v1 = p < n ? x.v[(p * (32u + HV) + 32u + h) * 16u + c / 8u + i % 8u] : uvec4(0u);
    uint at = (b * HV + h) * BLOCK;
    if (i < 64u) { m1 = U4(uvec2(m)).v[at / 8u + i]; }
    if (i < 16u) { g1 = V2(uvec2(m)).v[(at + AT_G) / 4u + i]; }
}
void stage(uint b) {
    uint i = LANE;
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        uint j = i + e * 128u;
        kq[b * NS + j / 256u * 256u + j % 16u / 2u * 32u + j % 256u / 16u * 2u + j % 2u] = a[e];
    }
    kq[b * NS + VALUES + i % 8u / 2u * 32u + i / 8u * 2u + i % 2u] = v1;
    if (i < 64u) { kq[b * NS + SYS + i] = m1; }
    if (i < 16u) { gs[b * 16u + i] = g1; }
}

void main() {
    uint h = gl_WorkGroupID.x / 2u, c0 = gl_WorkGroupID.x % 2u * 64u, c = c0 + gl_SubgroupID * 16u;
    uint blocks = (n + 15u) / 16u;
    ACC s[8];
#ifdef WHOLE
    [[unroll]] for (uint r = 0u; r < 8u; r++) { s[r] = ACC(0.0); }
#else
    [[unroll]] for (uint r = 0u; r < 8u; r++) { coopMatLoad(s[r], st.v, (h * 128u + c) * 128u + r * 16u, 128u, RM); }
#endif
    fetch(TURN(0u), h, c0);
    stage(0u);
    barrier();
    uint z = 0u;
    for (uint b = 0u; b < blocks; b++) {
        BM nb, tb;
        AM v;
        vec2 g[4];
        [[unroll]] for (uint e = 0u; e < 4u; e++) { g[e] = gs[z * 16u + COL(e)]; }
        float whole = gs[z * 16u + LAST].x;
        // (at the end the same once more: behind a condition the driver would copy what comes, and wait for it)
        fetch(TURN(min(b + 1u, blocks - 1u)), h, c0);
        ACC p = ACC(0.0), y = ACC(0.0);
        [[unroll]] for (uint r = 0u; r < 8u; r++) {
            AM f;
            [[unroll]] for (uint e = 0u; e < 8u; e++) { f[e] = float16_t(s[r][e]); }
            BM k, q;
            coopMatLoad(k, kq, z * NS + r * TS, 2u, CM);
            coopMatLoad(q, kq, z * NS + 256u + r * TS, 2u, CM);
            p = coopMatMulAdd(f, k, p);
            y = coopMatMulAdd(f, q, y);
        }
        coopMatLoad(v, kq, z * NS + VALUES + gl_SubgroupID * TS, 2u, CM);
        coopMatLoad(nb, kq, z * NS + SYS, 2u, RM);
        coopMatLoad(tb, kq, z * NS + SYS + TS, 2u, RM);
        [[unroll]] for (uint e = 0u; e < 8u; e++) { v[e] = float16_t(float(v[e]) - g[e & 3u].x * p[e]); }
        ACC d = coopMatMulAdd(v, nb, ACC(0.0));
        AM w;
        [[unroll]] for (uint e = 0u; e < 8u; e++) {
            v[e] = float16_t(d[e]);
            w[e] = float16_t(d[e] * g[e & 3u].y);
            y[e] *= g[e & 3u].x;
        }
        y = coopMatMulAdd(v, tb, y);
        coopMatStore(y, o.v, ((TURN(b) * 16u) * HV + h) * 128u + c, HV * 128u, CM);
        [[unroll]] for (uint r = 0u; r < 8u; r++) {
            BM k;
            coopMatLoad(k, kq, z * NS + r * TS, 2u, RM);
            s[r] = coopMatMulAdd(w, k, s[r] * whole);
        }
        z = 1u - z;
        stage(z);
        barrier();
    }
#ifndef WHOLE
    [[unroll]] for (uint r = 0u; r < 8u; r++) { coopMatStore(s[r], st.v, (h * 128u + c) * 128u + r * 16u, 128u, RM); }
#endif
}
