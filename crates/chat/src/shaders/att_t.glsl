#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "dims.glsl"
// Attention of T neighbouring queries over the blocks of keys any of them
// reads (`att_uni`), so that a key is loaded once for all of them. A
// workgroup is T queries and one key / value head with its 8 query heads, R =
// 8 T columns (query q, head h: column 8 q + h), filled up to a multiple of 16. The keys go by in parts of
// 256 (64 blocks), each subgroup with 16 of them:
//   1. scores of its 16 keys x R columns, those of keys a column does not
//      read left out;
//   2. the maxima so far and the probabilities (f16) through shared memory,
//      the sums and the output so far rescaled to the new maxima;
//   3. every subgroup adds the part's products for 16 of the 256 value
//      columns.
// Keys and values are gathered element by element; `ix` holds 0, 1, 2, ...
// and tells a lane which elements of a matrix it owns.
//   k, v [position][2][256] f16; q [Q][2][8][256] f16 (1 / 16 in it);
//   uni, cnt from `att_uni`; o [Q][2][8][256] f32; pos: the first query's position
// Grid: x = 2 heads, y = tiles of T queries; there are n.
#define SG 16u
layout(constant_id = 0) const uint T = 2;
const uint NT = (HG * T + 15u) / 16u;
const uint R = NT * 16u;
#define UMAX ((T * 513u + 63u) / 64u * 64u)
layout(local_size_x = 512) in;
layout(push_constant) uniform Pc { H2 k; H1 v; H1 qq; U1 uni; U1 cnt; F1 o; F1 ix; U1 pos; uint n; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define FM coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// queries' rows, R of 256, in tiles of 16 rows x 16 elements. Each lies in one piece: the lanes that
// load it are in each other's way where its rows lie apart. Values from one tile to the next (with
// a gap, for the stores' banks); probabilities [256 keys][R]
const uint TS = 272u;
shared float16_t qs[NT * 16u * TS];
shared float16_t p[256u * R];
shared uint ent[64];
// the part's entries; per subgroup and column a maximum or sum; per column
// the maximum and sum so far and the factor to the new maximum
shared float red[SG * R];
shared float mx[R], sm[R], fa[R];

void main() {
    uint tile = gl_WorkGroupID.y, g = gl_WorkGroupID.x, sg = gl_SubgroupID, i = LANE;
    uint y0 = tile * T, qn = min(T, n - y0), p0 = pos.v[0] + y0;
    for (uint j = i; j < R * 256u; j += 512u) {
        uint c = j / 256u, q = c / HG;
        qs[(c / 16u * 16u + j % 256u / 16u) * TS + c % 16u * 16u + j % 16u] = q < qn ? qq.v[((y0 + q) * 2u + g) * HG * 256u + c % HG * 256u + j % 256u] : float16_t(0.0);
    }
    if (i < R) { mx[i] = -1e30; sm[i] = 0.0; }
    AM ia;
    {
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> f;
        coopMatLoad(f, ix.v, 0u, 16u, RM);
        ia = AM(f);
    }
    uint ar[8], ac[8];
    [[unroll]] for (uint q = 0u; q < 8u; q++) { uint e = uint(ia[q]); ar[q] = e / 16u; ac[q] = e % 16u; }
    FM ib;
    coopMatLoad(ib, ix.v, 0u, 16u, RM);
    uint br[8], bc[8];
    [[unroll]] for (uint q = 0u; q < 8u; q++) { uint e = uint(ib[q]); br[q] = e / 16u; bc[q] = e % 16u; }

    uint cn = cnt.v[tile], ub = tile * UMAX;
    FM acc[NT];
    [[unroll]] for (uint t = 0u; t < NT; t++) { acc[t] = FM(0.0); }
    for (uint s0 = 0u; s0 < cn; s0 += 64u) {
        if (i < 64u) { ent[i] = s0 + i < cn ? uni.v[ub + s0 + i] : 0u; }
        barrier();
        // 1. scores of keys 16 sg ... of the part
        FM sc[NT];
        [[unroll]] for (uint t = 0u; t < NT; t++) { sc[t] = FM(0.0); }
        bool mine = s0 + sg * 4u < cn;
        if (mine) {
            // a lane's elements come in pairs of neighbors in a row
            uint at[4];
            [[unroll]] for (uint q = 0u; q < 4u; q++) {
                uint r = ar[2u * q];
                at[q] = ((ent[sg * 4u + r / 4u] >> 8u) * 4u + (r & 3u)) * 256u + g * 128u + ac[2u * q] / 2u;
            }
            [[unroll]] for (uint d = 0u; d < 16u; d++) {
                AM a;
                [[unroll]] for (uint q = 0u; q < 4u; q++) {
                    f16vec2 p2 = k.v[at[q] + d * 8u];
                    a[2u * q] = p2.x;
                    a[2u * q + 1u] = p2.y;
                }
                [[unroll]] for (uint t = 0u; t < NT; t++) {
                    BM b;
                    coopMatLoad(b, qs, (t * 16u + d) * TS, 16u, CM);
                    sc[t] = coopMatMulAdd(a, b, sc[t]);
                }
            }
        }
        // which elements count, and the maxima of the part
        float m[R];
        [[unroll]] for (uint c = 0u; c < R; c++) { m[c] = -1e30; }
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            [[unroll]] for (uint q = 0u; q < 8u; q++) {
                uint r = br[q], c = t * 16u + bc[q], e = sg * 4u + r / 4u;
                uint key = (ent[e] >> 8u) * 4u + (r & 3u);
                bool on = mine && s0 + e < cn && (HG * T % 16u == 0u || c / HG < T) && (ent[e] >> (c / HG) & 1u) != 0u && key <= p0 + c / HG;
                sc[t][q] = on ? sc[t][q] : -1e30;
                [[unroll]] for (uint cc = 0u; cc < 16u; cc++) {
                    if (bc[q] == cc) { m[t * 16u + cc] = max(m[t * 16u + cc], sc[t][q]); }
                }
            }
        }
        [[unroll]] for (uint c = 0u; c < R; c += 4u) {
            vec4 v = subgroupMax(vec4(m[c], m[c + 1u], m[c + 2u], m[c + 3u]));
            if (subgroupElect()) { red[sg * R + c] = v.x; red[sg * R + c + 1u] = v.y; red[sg * R + c + 2u] = v.z; red[sg * R + c + 3u] = v.w; }
        }
        barrier();
        if (i < R) {
            float a = mx[i], b = a;
            for (uint s = 0u; s < SG; s++) { b = max(b, red[s * R + i]); }
            mx[i] = b;
            fa[i] = exp(a - b);
        }
        barrier();
        // 2. probabilities and their sums
        float l[R];
        [[unroll]] for (uint c = 0u; c < R; c++) { l[c] = 0.0; }
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            [[unroll]] for (uint q = 0u; q < 8u; q++) {
                uint c = t * 16u + bc[q];
                float e = sc[t][q] > -1e29 ? exp(sc[t][q] - mx[c]) : 0.0;
                p[(sg * 16u + br[q]) * R + c] = float16_t(e);
                [[unroll]] for (uint cc = 0u; cc < 16u; cc++) {
                    if (bc[q] == cc) { l[t * 16u + cc] += e; }
                }
            }
        }
        [[unroll]] for (uint c = 0u; c < R; c += 4u) {
            vec4 v = subgroupAdd(vec4(l[c], l[c + 1u], l[c + 2u], l[c + 3u]));
            if (subgroupElect()) { red[sg * R + c] = v.x; red[sg * R + c + 1u] = v.y; red[sg * R + c + 2u] = v.z; red[sg * R + c + 3u] = v.w; }
        }
        barrier();
        if (i < R) {
            float s = sm[i] * fa[i];
            for (uint k = 0u; k < SG; k++) { s += red[k * R + i]; }
            sm[i] = s;
        }
        // 3. values: rows = value columns, columns = keys
        [[unroll]] for (uint t = 0u; t < NT; t++) {
            [[unroll]] for (uint q = 0u; q < 8u; q++) { acc[t][q] *= fa[t * 16u + bc[q]]; }
        }
        uint parts = min(16u, (cn - s0 + 3u) / 4u);
        for (uint c = 0u; c < parts; c++) {
            AM a;
            [[unroll]] for (uint q = 0u; q < 8u; q++) {
                uint kc = ac[q], e = c * 4u + kc / 4u;
                uint key = (ent[e] >> 8u) * 4u + (kc & 3u);
                a[q] = v.v[key * 512u + g * 256u + sg * 16u + ar[q]];
            }
            [[unroll]] for (uint t = 0u; t < NT; t++) {
                BM pb;
                coopMatLoad(pb, p, c * 16u * R + t * 16u, R, RM);
                acc[t] = coopMatMulAdd(a, pb, acc[t]);
            }
        }
        barrier();
    }
    [[unroll]] for (uint t = 0u; t < NT; t++) {
        [[unroll]] for (uint q = 0u; q < 8u; q++) {
            uint c = t * 16u + bc[q], qi = c / HG;
            if (qi < qn) {
                o.v[((y0 + qi) * 2u + g) * HG * 256u + c % HG * 256u + sg * 16u + br[q]] = acc[t][q] / sm[c];
            }
        }
    }
}
