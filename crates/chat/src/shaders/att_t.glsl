#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_clustered : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
#include "kv.glsl"
// Attention of T neighbouring queries over the blocks of keys any of them reads (`att_uni`), so that a key is
// loaded once for all of them. A workgroup is T queries and one key / value head with its HG query heads: R = HG T
// rows (query q, head h: row HG q + h), filled up to a multiple of 16. The keys go by in parts of 64 (16 blocks):
//   1. every subgroup scores 16 of them, exact in int32; those a row does not read are left out;
//   2. the rows' largest scores, then the weights times the values' scales, go through shared memory: 16 bits of the
//      part's largest one of the row, as two matrices of bytes (with 8 bits the long tail of small weights is lost);
//   3. every subgroup adds the products of the part's weights with 64 of the 256 value columns, exact in int32, to
//      the sums so far, rescaled to the new largest score, and scores its keys of the next part.
// A lane has the rows j and j + 8 of a matrix of 16 x 16, j its number / 4, and with c = its number % 4 the columns 2 c,
// 2 c + 1, 2 c + 8, 2 c + 9; of a second factor of 32 x 16 bytes the columns j and j + 8 and the rows 4 c .. 4 c + 3 and
// 16 + 4 c .. 16 + 4 c + 3. The orders of dimensions, keys and value columns in the matrices are free, and such that
// what a lane loads, stages or stores lies side by side; its four scores of a row are a block's four positions.
//   k, v: keys and values of all positions; q [Q][2][HG][256] int8, for each a scale (1 / 16 in it) behind those of
//   the rows up to the next multiple of 16; uni, cnt from `att_uni`; o [Q][2][HG][256] f32; pos: the first query's position
// Grid: x = 2 heads, y = tiles of T queries; there are n.
#define SG 4u
layout(constant_id = 0) const uint T = 2;
layout(local_size_x = 128) in;
const uint NT = (HG * T + 15u) / 16u, R = NT * 16u;
#define UMAX ((T * 513u + 63u) / 64u * 64u)
layout(push_constant) uniform Pc { U4 k; V2U v; U4 qq; U1 uni; U1 cnt; V4 o; U1 pos; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define SM coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define QM coopmat<int8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define WM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define KM coopmat<int8_t, gl_ScopeSubgroup, 32, 16, gl_MatrixUseB>
// of the elements 0-7 of a sum that a lane holds, which of its two rows
#define HALF(e) ((e) >> 2u)

// blocks of a part, a subgroup's tiles of 16 value columns, tiles of 32 keys of a part
const uint PB = 16u, VT = 4u, KT = 2u;
// the score of a key that a row does not read: less than the largest one at the start, so that it weighs nothing
#define NONE -2e30

// queries [NT][8 tiles][16 rows][32 bytes]; the weights' lower and upper bytes [2][NT][KT][16 rows][32 bytes]
shared uvec4 qs[NT * 8u * 32u];
const uint WS = NT * KT * 32u;
shared uvec4 ws[2u * WS];
// the entries of the part and of the next one
shared uint ent[2u * PB];
// by row and subgroup the largest score, and the largest weight times a value's scale (in powers of 2); sums
shared vec2 red[R * SG];
shared float scale[R];

// A second factor from a lane's words. (By shifts the driver leaves them whole, by `unpack8` it takes them to pieces; and
// so it does with words from the loop's last turn, but not with what it computes here: the push constant's bits are 0.)
KM made(uvec4 w) {
    w ^= n >> 24u;
    KM m;
    [[unroll]] for (uint i = 0u; i < 16u; i++) { m[i] = int8_t(w[i / 4u] >> (8u * (i % 4u))); }
    return m;
}

// A lane's part of the subgroup's 16 keys: two of the block `load`, and the scales of all four keys of the block `own`
// and of their values.
struct Keys { uvec4 a[4]; uvec4 b[4]; vec4 ks; vec4 vs; };
Keys keys_of(uint g, uint load, uint own) {
    uint j = gl_SubgroupInvocationID >> 2u, c = gl_SubgroupInvocationID & 3u;
    uint at = ((load * 4u + (j & 1u)) * 2u + g) * 16u + c;
    Keys r;
    [[unroll]] for (uint m = 0u; m < 4u; m++) {
        r.a[m] = k.v[at + m * 4u];
        r.b[m] = k.v[at + 64u + m * 4u];
    }
    V4 s = V4(scales_at(uint64_t(k), uint64_t(v)));
    r.ks = s.v[own * 4u + g];
    r.vs = s.v[own * 4u + 2u + g];
    return r;
}

// The scores of these keys, for rows with the scales `f`.
void score(Keys x, vec2 f[NT], out ACC sc[NT]) {
    SM s[NT];
    [[unroll]] for (uint t = 0u; t < NT; t++) { s[t] = SM(0); }
    [[unroll]] for (uint d = 0u; d < 8u; d++) {
        uint m = d / 2u, e = d % 2u * 2u;
        KM b = made(uvec4(x.a[m][e], x.a[m][e + 1u], x.b[m][e], x.b[m][e + 1u]));
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            QM a;
            coopMatLoad(a, qs, (t * 8u + d) * 32u, 2u, RM);
            s[t] = coopMatMulAdd(a, b, s[t]);
        }
    }
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        [[unroll]] for (uint e = 0u; e < 8u; e++) { sc[t][e] = float(s[t][e]) * (f[t][HALF(e)] * x.ks[e & 3u]); }
    }
}

void main() {
    uint tile = gl_WorkGroupID.y, g = gl_WorkGroupID.x, sg = gl_SubgroupID, i = LANE;
    uint j = gl_SubgroupInvocationID >> 2u, c = gl_SubgroupInvocationID & 3u;
    uint y0 = tile * T, qn = min(T, n - y0), p0 = pos.v[0] + y0;
    for (uint u = i; u < R * 16u; u += 128u) {
        // 16 bytes of a row: 4 for each of two places in two tiles
        uint r = u / 16u, e = u % 16u, q = r / HG;
        uvec4 w = q < qn ? qq.v[(((y0 + q) * 2u + g) * HG + r % HG) * 16u + e] : uvec4(0u);
        uint at = (r / 16u * 8u + e / 4u * 2u) * 32u + r % 16u * 2u;
        qs[at][e % 4u] = w.x;
        qs[at + 1u][e % 4u] = w.y;
        qs[at + 32u][e % 4u] = w.z;
        qs[at + 33u][e % 4u] = w.w;
    }
    if (i < R) {
        uint q = i / HG;
        F1 s = F1(uint64_t(qq) + uint64_t((n + 15u) / 16u * 16u * HQ * 256u));
        // (the scores are powers of 2)
        scale[i] = q < qn ? s.v[((y0 + q) * 2u + g) * HG + i % HG] * 1.44269504 : 0.0;
    }
    uint cn = cnt.v[tile], ub = tile * UMAX;
    if (i < 2u * PB) { ent[i] = i < cn ? uni.v[ub + i] : 0u; }
    barrier();

    // of the lane's rows: their scales, the largest score, the lane's part of the sum of the weights
    vec2 qf[NT], top[NT], sum[NT];
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        qf[t] = vec2(scale[t * 16u + j], scale[t * 16u + 8u + j]);
        top[t] = vec2(-1e30);
        sum[t] = vec2(0.0);
    }
    ACC acc[NT * VT];
    [[unroll]] for (uint t = 0u; t < NT * VT; t++) { acc[t] = ACC(0.0); }
    // (the part's half of `ent`; the block whose scores the lane has)
    uint part = 0u, own = ent[sg * 4u + c];
    Keys x = keys_of(g, ent[sg * 4u + j / 2u] >> 8u, own >> 8u);
    ACC sc[NT];
    score(x, qf, sc);
    vec4 vs = x.vs;
    for (uint s0 = 0u; s0 < cn; s0 += PB) {
        // what is loaded comes while the weights are made: this part's values, the next one's keys, the entries of
        // the one after it (scores alone go on to the next turn: the driver would wait for a load to hand it over)
        uvec2 w[2u * KT * VT];
        [[unroll]] for (uint b = 0u; b < 2u * KT; b++) {
            uint at = (ent[part * PB + b * 4u + c] >> 8u) * 256u + g * 128u + j;
            [[unroll]] for (uint d = 0u; d < VT; d++) { w[b * VT + d] = v.v[at + (sg * VT + d) * 8u]; }
        }
        bool more = s0 + PB < cn;
        uint now = own, far = 0u;
        if (more) {
            uint to = (1u - part) * PB + sg * 4u;
            own = ent[to + c];
            x = keys_of(g, ent[to + j / 2u] >> 8u, own >> 8u);
            if (i < PB) { far = s0 + 2u * PB + i < cn ? uni.v[ub + s0 + 2u * PB + i] : 0u; }
        }
        // which scores count: the block is the query's, and the key not behind it
        bool mine = s0 + sg * 4u + c < cn;
        uint first = (now >> 8u) * 4u;
        vec4 lv = mine ? log2(vs) : vec4(0.0);
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            vec4 m = vec4(NONE);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                uint q = (t * 16u + j + 8u * HALF(e)) / HG;
                bool on = mine && (now >> q & 1u) != 0u && first + (e & 3u) <= p0 + q;
                sc[t][e] = on ? sc[t][e] : NONE;
                m[HALF(e)] = max(m[HALF(e)], sc[t][e]);
                m[2u + HALF(e)] = max(m[2u + HALF(e)], sc[t][e] + lv[e & 3u]);
            }
            m = subgroupClusteredMax(m, 4u);
            if (c == 0u) {
                red[(t * 16u + j) * SG + sg] = m.xz;
                red[(t * 16u + j + 8u) * SG + sg] = m.yw;
            }
        }
        barrier();
        // 2. the weights
        vec2 less[NT], back[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            vec2 r = top[t], big = vec2(NONE);
            [[unroll]] for (uint s = 0u; s < SG; s++) {
                vec2 a = red[(t * 16u + j) * SG + s], b = red[(t * 16u + j + 8u) * SG + s];
                r = max(r, vec2(a.x, b.x));
                big = max(big, vec2(a.y, b.y));
            }
            less[t] = exp2(top[t] - r);
            back[t] = exp2(big - r) / 65535.0;
            sum[t] *= less[t];
            top[t] = r;
            [[unroll]] for (uint h = 0u; h < 2u; h++) {
                vec4 a = vec4(sc[t][h * 4u], sc[t][h * 4u + 1u], sc[t][h * 4u + 2u], sc[t][h * 4u + 3u]);
                vec4 p = exp2(a - r[h]);
                sum[t][h] += p.x + p.y + p.z + p.w;
                uvec4 q = uvec4(roundEven(65535.0 * exp2(min(a + lv - big[h], 0.0))));
                // (a row's 32 bytes are 8 blocks)
                uint at = (t * KT + sg / 2u) * 32u + (j + 8u * h) * 2u + sg % 2u;
                ws[at][c] = pack32(u8vec4(q & 255u));
                ws[WS + at][c] = pack32(u8vec4(q >> 8u));
            }
        }
        barrier();
        // 3. the values
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            WM low[KT], high[KT];
            [[unroll]] for (uint z = 0u; z < KT; z++) {
                coopMatLoad(low[z], ws, (t * KT + z) * 32u, 2u, RM);
                coopMatLoad(high[z], ws, WS + (t * KT + z) * 32u, 2u, RM);
            }
            [[unroll]] for (uint d = 0u; d < VT; d++) {
                SM a = SM(0), b = SM(0);
                [[unroll]] for (uint z = 0u; z < KT; z++) {
                    uvec2 l = w[2u * z * VT + d], r = w[(2u * z + 1u) * VT + d];
                    KM v = made(uvec4(l.x, r.x, l.y, r.y));
                    a = coopMatMulAdd(low[z], v, a);
                    b = coopMatMulAdd(high[z], v, b);
                }
                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                    acc[t * VT + d][e] = fma(acc[t * VT + d][e], less[t][HALF(e)], float(a[e] + b[e] * 256) * back[t][HALF(e)]);
                }
            }
        }
        // (nobody reads these entries any more)
        if (more && i < PB) { ent[part * PB + i] = far; }
        part = 1u - part;
        if (more) {
            score(x, qf, sc);
            vs = x.vs;
        }
        barrier();
    }
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        vec2 a = subgroupClusteredAdd(sum[t], 4u);
        if (c == 0u) {
            red[(t * 16u + j) * SG + sg].x = a.x;
            red[(t * 16u + j + 8u) * SG + sg].x = a.y;
        }
    }
    barrier();
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uint r = t * 16u + j + 8u * h, q = r / HG;
            if (q >= qn) { continue; }
            float a = 0.0;
            [[unroll]] for (uint s = 0u; s < SG; s++) { a += red[r * SG + s].x; }
            [[unroll]] for (uint d = 0u; d < VT; d++) {
                // (a matrix' columns 2 c, 2 c + 8, 2 c + 1, 2 c + 9 are the value columns 4 c .. 4 c + 3)
                ACC s = acc[t * VT + d];
                vec4 o4 = vec4(s[h * 4u], s[h * 4u + 2u], s[h * 4u + 1u], s[h * 4u + 3u]);
                o.v[(((y0 + q) * 2u + g) * HG + r % HG) * 64u + (sg * VT + d) * 4u + c] = o4 / a;
            }
        }
    }
}
