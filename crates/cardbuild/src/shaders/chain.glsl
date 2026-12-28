#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "level.glsl"
// One chain of the trellis code for groups of `cr` rows of a dense matrix: the search of `trellis.glsl`
// over the weights `j0` to `j0 + L` (in the encoder's order, L = k / 32) of every row of a group, for all
// groups at once, so that what the chains before cost each weight is one matrix product before it.
// A workgroup encodes one group, an invocation is a state. `rows` lists each group's rows, the chain's last
// row first. `e` [..][k] has the errors of the weights that are chosen and the others' values, `t` [..][L] the
// feedback `sum_i m[j][i] e[i]` over i < j0 + L, `s` a scale a row, `m` [k][k] and `d` [k] the feedback
// (`trellis::Feedback`). Writes the codes `c` [..][k] (a byte a weight, in the matrix' order) and the errors.
//
// It goes by blocks of STEP weights, in units of a row's scale. A state has, for each weight of the block that
// is still to come, what the choices on its path cost it (`sx`): those of the open blocks before by a product
// of the paths' levels with the feedback, those within the block added as they are made. What is chosen for
// good goes into `tl`, the rest of the row's weights with their feedback. So a survivor is copied from
// state to state, and nothing is traced back.
// Grid: the groups.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint L = 208;
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B1 { uint8_t v[]; };
layout(push_constant) uniform Pc { F1 s; F1 m; F1 d; F1 t; B1 c; F1 e; U1 rows; uint k; uint cr; uint j0; };

// (`trellis::STEP`, and `DELAY` in blocks)
#define STEP 16u
#define OLD 3u
#define BLOCKS (L / STEP)

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define HAC coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define IM coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// of the open blocks, the oldest first: each state's levels and codes
shared uvec4 hl[OLD * 256u];
shared uvec2 hn[OLD * 256u];
// the feedback of the block's weights [STEP] to those of the open blocks, and to each other
shared uvec4 mx[OLD * 2u * STEP], mb[2u * STEP];
shared float tl[L], dq[STEP];
// a state's cost and the weight with its feedback; what its path adds to the block's weights; its codes in the
// block, and the state it had before
shared vec2 ct[256];
shared uvec4 sx[512];
shared uvec2 nx[256];
shared uint an[256];
shared float red[8];
shared uint ix[8];
// the best path's open blocks
shared uvec4 wl[OLD + 1u];
shared uvec2 wn[OLD + 1u];

uvec4 half8(vec4 a, vec4 b) {
    return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
f16vec4 lo4(uvec4 v) { return f16vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y)); }
f16vec4 hi4(uvec4 v) { return f16vec4(unpackFloat2x16(v.z), unpackFloat2x16(v.w)); }
uvec4 pack8(f16vec4 a, f16vec4 b) {
    return uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
}

// the column of the `j`th weight the encoder visits (`trellis::order`)
uint col(uint j) {
    uint u = k - 1u - j, p = u % L;
    return 2u * ((p >> 1u) * 32u + u / L) + (p & 1u);
}

// the window of the block's weight i: its code and the two before it, the last of the block lowest in `n`
uint window(uvec2 n, uint before, uint i) {
    uint at = 4u * (15u - i);
    uint v = at < 32u ? n.x >> at : n.y >> (at - 32u);
    if (at > 20u && at < 32u) { v |= n.y << (32u - at); }
    if (at > 52u) { v |= before << (64u - at); }
    return v & 4095u;
}
uvec4 levels(uvec2 n, uint before) {
    uvec4 h;
    [[unroll]] for (uint u = 0u; u < 4u; u++) {
        uint v = 0u;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            v |= (uint(int(level(window(n, before, 4u * u + i)))) & 255u) << (8u * i);
        }
        h[u] = v;
    }
    return h;
}

void main() {
    uint a = LANE, lane = gl_SubgroupInvocationID, wp = gl_SubgroupID;
    uint g0 = GROUP * cr, all = cr * BLOCKS;
    float lv[16];
    [[unroll]] for (uint b = 0u; b < 16u; b++) { lv[b] = level(b << 8u | a); }
    float cost = 0.0;
    for (uint n = 0u; n < all; n++) {
        // the block's row, its first weight there
        uint row = rows.v[g0 + n / BLOCKS], at = (n % BLOCKS) * STEP, j = j0 + at;
        float sc = s.v[row];
        // the open blocks that the block's weights depend on
        uint near = min(n % BLOCKS, OLD);
        if (at == 0u) {
            uint o = row * k + j0, to = row * L;
            for (uint i = a; i < L; i += 256u) { tl[i] = (e.v[o + i] + t.v[to + i]) / sc; }
        }
        if (a < 32u) {
            uint i = a >> 1u, r = (a & 1u) * 8u;
            vec4 x, y;
            [[unroll]] for (uint u = 0u; u < 4u; u++) {
                x[u] = m.v[(j + r + u) * k + j + i];
                y[u] = m.v[(j + r + 4u + u) * k + j + i];
            }
            mb[a] = half8(x, y);
        } else if (a < 48u) {
            uint i = a - 32u;
            dq[i] = d.v[j + i] * sc * sc;
        }
        if (a < OLD * 32u && a / 32u >= OLD - near) {
            // [open block][weight][its 16]
            uint i = a / 32u, r = (a & 31u) >> 1u, q = (a & 1u) * 8u;
            uint o = (j + r) * k + j - (OLD - i) * STEP + q;
            mx[a] = half8(vec4(m.v[o], m.v[o + 1u], m.v[o + 2u], m.v[o + 3u]), vec4(m.v[o + 4u], m.v[o + 5u], m.v[o + 6u], m.v[o + 7u]));
        }
        barrier();
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            ACC sum = ACC(0.0);
            uint st = wp * 32u + h * 16u;
            [[unroll]] for (uint i = 0u; i < OLD; i++) {
                if (i >= OLD - near) {
                    IM l;
                    BM f;
                    coopMatLoad(l, hl, i * 256u + st, 1u, RM);
                    coopMatLoad(f, mx, i * 32u, 2u, CM);
                    sum = coopMatMulAdd(AM(l), f, sum);
                }
            }
            coopMatStore(HAC(sum), sx, st * 2u, 2u, RM);
        }
        barrier();
        f16vec4 x[4];
        {
            uvec4 p = sx[2u * a], q = sx[2u * a + 1u];
            x[0] = lo4(p); x[1] = hi4(p); x[2] = lo4(q); x[3] = hi4(q);
        }
        uvec2 own = uvec2(0u);
        uint before = a;
        [[unroll]] for (uint r = 0u; r < STEP; r++) {
            barrier();
            {
                // cost + dq (u - v)^2 = x + v (dq v + y)
                float u = tl[at + r] - float(x[r >> 2u][r & 3u]), q = u * dq[r];
                ct[a] = vec2(fma(u, q, cost), -2.0 * q);
            }
            if (r < 7u) { sx[2u * a] = pack8(x[0], x[1]); }
            if (r < 15u) { sx[2u * a + 1u] = pack8(x[2], x[3]); }
            nx[a] = own;
            an[a] = before;
            barrier();
            float dj = dq[r];
            uint best = 0x7F7FFFFFu;
            if (n == 0u && r < 2u) {
                // (the chain's last byte follows itself)
                uint b = a & 15u;
                vec2 v = ct[b * 16u + (a >> 4u)];
                float y = level(b << 8u | a);
                best = (floatBitsToUint(max(fma(fma(dj, y, v.y), y, v.x), 0.0)) & ~15u) | b;
            } else {
                [[unroll]] for (uint b = 0u; b < 16u; b++) {
                    vec2 v = ct[b * 16u + (a >> 4u)];
                    float cc = fma(fma(dj, lv[b], v.y), lv[b], v.x);
                    best = min(best, (floatBitsToUint(cc) & ~15u) | b);
                }
            }
            uint bb = best & 15u;
            cost = uintBitsToFloat(best & ~15u);
            uint p = bb * 16u + (a >> 4u);
            own = nx[p];
            own = uvec2(own.x << 4u | (a & 15u), own.y << 4u | own.x >> 28u);
            before = an[p];
            float16_t v = float16_t(level(bb << 8u | a));
            if (r < 7u) {
                uvec4 q = sx[2u * p], f = mb[2u * r];
                x[0] = fma(lo4(f), f16vec4(v), lo4(q));
                x[1] = fma(hi4(f), f16vec4(v), hi4(q));
            }
            if (r < 15u) {
                uvec4 q = sx[2u * p + 1u], f = mb[2u * r + 1u];
                x[2] = fma(lo4(f), f16vec4(v), lo4(q));
                x[3] = fma(hi4(f), f16vec4(v), hi4(q));
            }
        }
        // the paths' open blocks, and the least cost, the first state of it
        uvec4 l[OLD + 1u];
        uvec2 c4[OLD + 1u];
        [[unroll]] for (uint i = 0u; i < OLD; i++) { l[i] = hl[i * 256u + before]; c4[i] = hn[i * 256u + before]; }
        l[OLD] = levels(own, before);
        c4[OLD] = own;
        float mn = subgroupMin(cost);
        uint mi = subgroupMin(cost == mn ? a : 0xFFFFFFFFu);
        if (lane == 0u) { red[wp] = mn; ix[wp] = mi; }
        barrier();
        mn = red[0];
        mi = ix[0];
        for (uint i = 1u; i < 8u; i++) {
            if (red[i] < mn) { mn = red[i]; mi = ix[i]; }
        }
        cost -= mn;
        [[unroll]] for (uint i = 0u; i < OLD; i++) { hl[i * 256u + a] = l[i + 1u]; hn[i * 256u + a] = c4[i + 1u]; }
        if (a == mi) {
            [[unroll]] for (uint i = 0u; i <= OLD; i++) { wl[i] = l[i]; wn[i] = c4[i]; }
        }
        barrier();
        bool last = n + 1u == all;
        if (n >= OLD && ((c4[0].x ^ wn[0].x) & 255u) != 0u) { cost = 1e30; }
        // what is chosen for good: the oldest open block, at the end all
        uint i = a >> 4u, r = a & 15u;
        if (i <= (last ? OLD : 0u) && n + i >= OLD) {
            uint b = n + i - OLD, o = rows.v[g0 + b / BLOCKS], cj = j0 + (b % BLOCKS) * STEP + r;
            uint q = 4u * (15u - r);
            c.v[o * k + col(cj)] = uint8_t((q < 32u ? wn[i].x >> q : wn[i].y >> (q - 32u)) & 15u);
            e.v[o * k + cj] -= s.v[o] * float(int(wl[i][r >> 2u] << (24u - 8u * (r & 3u))) >> 24);
        }
        if (n >= OLD && (n - OLD) / BLOCKS == (n + 1u) / BLOCKS) {
            uint from = ((n - OLD) % BLOCKS) * STEP;
            vec4 v[4];
            [[unroll]] for (uint u = 0u; u < 4u; u++) {
                v[u] = vec4(unpack8(int(wl[0][u])));
            }
            for (uint x = a; x < L; x += 256u) {
                if (x < at + STEP) { continue; }
                uint o = ((j0 + x) * k + j0 + from) / 4u;
                precise float f = dot(V4(uvec2(m)).v[o], v[0]);
                f += dot(V4(uvec2(m)).v[o + 1u], v[1]);
                f += dot(V4(uvec2(m)).v[o + 2u], v[2]);
                f += dot(V4(uvec2(m)).v[o + 3u], v[3]);
                tl[x] -= f;
            }
        }
        barrier();
    }
}
