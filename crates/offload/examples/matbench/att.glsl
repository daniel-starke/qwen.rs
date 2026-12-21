#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// Attention of one query over its 512 selected blocks of 4 keys and the
// incomplete last block (`matbench attn`). A workgroup is one query and one
// key / value head with its 8 query heads:
//   1. every subgroup scores its share of the keys, 16 keys (4 blocks) x 8
//      heads at a time, and keeps the scores in registers;
//   2. the maxima and sums go through shared memory, the probabilities
//      (f16) too;
//   3. every subgroup computes 16 of the 256 value columns over all keys.
// The blocks are anywhere, so the key and value matrices are filled element
// by element; `ix` holds 0, 1, 2, ... and tells a lane which elements of a
// matrix it owns.
//   k, v [pos][2][256] f16; q [Q][2][8][256] f16 (1 / 16 in it);
//   sel [Q][512], ~0 = none; o [Q][2][8][256] f32
// Grid: x = 2 heads, y = queries. Query y is position p0 + y.
#define SG 16u
#define CH 129u
#define CPS 9u
layout(local_size_x = 512) in;
layout(set = 0, binding = 0, std430) readonly buffer Kb { f16vec2 k[]; };
layout(set = 0, binding = 1, std430) readonly buffer Vb { float16_t v[]; };
layout(set = 0, binding = 2, std430) readonly buffer Qb { float16_t qq[]; };
layout(set = 0, binding = 3, std430) readonly buffer Sl { uint sel[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Ob { float o[]; };
layout(set = 0, binding = 5, std430) readonly buffer Ib { float ix[]; };
layout(push_constant) uniform Pc { uint p0; uint q0; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseB>
#define FM coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>

shared float16_t p[CH * 16u * 8u];
shared vec4 red[SG * 2u];

// position of key `i` of chunk `c`, ~0 = none
uint keypos(uint c, uint i, uint y, uint t) {
    uint e = c * 4u + i / 4u, b = ~0u;
    if (e < 512u) { b = sel[y * 512u + e]; } else if (e == 512u) { b = (t + 1u) / 4u; }
    if (b == ~0u) { return b; }
    uint r = b * 4u + (i & 3u);
    return r <= t ? r : ~0u;
}

void main() {
    uint y = q0 + gl_WorkGroupID.y, g = gl_WorkGroupID.x, t = p0 + gl_WorkGroupID.y;
    uint sg = gl_SubgroupID;
    uint qb = (y * 2u + g) * 2048u;
    AM ia;
    {
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> f;
        coopMatLoad(f, ix, 0u, 16u, RM);
        ia = AM(f);
    }
    uint ar[8], ac[8];
    [[unroll]] for (uint q = 0u; q < 8u; q++) { uint i = uint(ia[q]); ar[q] = i / 16u; ac[q] = i % 16u; }
    FM ib;
    coopMatLoad(ib, ix, 0u, 8u, RM);
    uint br[4], bc[4];
    [[unroll]] for (uint q = 0u; q < 4u; q++) { uint i = uint(ib[q]); br[q] = i / 8u; bc[q] = i % 8u; }

    BM b[16];
    [[unroll]] for (uint d = 0u; d < 16u; d++) { coopMatLoad(b[d], qq, qb + d * 16u, 256u, CM); }
    FM s[CPS];
    float m[8];
    [[unroll]] for (uint h = 0u; h < 8u; h++) { m[h] = -1e30; }
    [[unroll]] for (uint c = 0u; c < CPS; c++) {
        s[c] = FM(0.0);
        uint cc = c * SG + sg;
        if (cc < CH) {
            // a lane's elements come in pairs of neighbors in a row
            uint at[4];
            [[unroll]] for (uint q = 0u; q < 4u; q++) {
                uint r = keypos(cc, ar[2u * q], y, t);
                at[q] = (r == ~0u ? 0u : r) * 256u + g * 128u + ac[2u * q] / 2u;
            }
            [[unroll]] for (uint d = 0u; d < 16u; d++) {
                AM a;
                [[unroll]] for (uint q = 0u; q < 4u; q++) {
                    f16vec2 p2 = k[at[q] + d * 8u];
                    a[2u * q] = p2.x;
                    a[2u * q + 1u] = p2.y;
                }
                s[c] = coopMatMulAdd(a, b[d], s[c]);
            }
            [[unroll]] for (uint q = 0u; q < 4u; q++) {
                if (keypos(cc, br[q], y, t) == ~0u) { s[c][q] = -1e30; }
                [[unroll]] for (uint h = 0u; h < 8u; h++) {
                    if (bc[q] == h) { m[h] = max(m[h], s[c][q]); }
                }
            }
        }
    }
    vec4 m0 = subgroupMax(vec4(m[0], m[1], m[2], m[3])), m1 = subgroupMax(vec4(m[4], m[5], m[6], m[7]));
    if (subgroupElect()) { red[2u * sg] = m0; red[2u * sg + 1u] = m1; }
    barrier();
    [[unroll]] for (uint i = 0u; i < SG; i++) { m0 = max(m0, red[2u * i]); m1 = max(m1, red[2u * i + 1u]); }
    barrier();
    float l[8];
    [[unroll]] for (uint h = 0u; h < 8u; h++) { m[h] = h < 4u ? m0[h] : m1[h - 4u]; l[h] = 0.0; }
    [[unroll]] for (uint c = 0u; c < CPS; c++) {
        uint cc = c * SG + sg;
        if (cc < CH) {
            [[unroll]] for (uint q = 0u; q < 4u; q++) {
                float e = 0.0;
                [[unroll]] for (uint h = 0u; h < 8u; h++) {
                    if (bc[q] == h) { e = exp(s[c][q] - m[h]); l[h] += e; }
                }
                p[(cc * 16u + br[q]) * 8u + bc[q]] = float16_t(e);
            }
        }
    }
    m0 = subgroupAdd(vec4(l[0], l[1], l[2], l[3]));
    m1 = subgroupAdd(vec4(l[4], l[5], l[6], l[7]));
    if (subgroupElect()) { red[2u * sg] = m0; red[2u * sg + 1u] = m1; }
    barrier();
    m0 = vec4(0.0);
    m1 = vec4(0.0);
    [[unroll]] for (uint i = 0u; i < SG; i++) { m0 += red[2u * i]; m1 += red[2u * i + 1u]; }

    FM acc = FM(0.0);
    for (uint c = 0u; c < CH; c++) {
        AM a;
        // rows = value columns, columns = keys
        [[unroll]] for (uint q = 0u; q < 8u; q++) {
            uint r = keypos(c, ac[q], y, t);
            a[q] = v[(r == ~0u ? 0u : r) * 512u + g * 256u + sg * 16u + ar[q]];
        }
        BM pb;
        coopMatLoad(pb, p, c * 128u, 8u, RM);
        acc = coopMatMulAdd(a, pb, acc);
    }
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        acc[q] /= bc[q] < 4u ? m0[bc[q] & 3u] : m1[bc[q] & 3u];
    }
    coopMatStore(acc, o, qb + sg * 16u, 256u, CM);
}
