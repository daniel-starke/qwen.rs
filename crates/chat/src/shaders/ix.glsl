#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "rope.glsl"
// What the block indexer scores, int8 with a scale per row of 128, from its
// projection `x` [n][5][128]: 4 query heads, then a key.
//   QUERY  a query's heads, normalized and rotated, to `o` [n][4][128]. Their
//          scales `s` [n][4][8] f16 stand in column n % 8, the others are 0
//          (`idx.glsl`). They are 4 times too large: there the products are
//          divided by 64, so that the scores are a 16th of the sums.
//          Grid: x = 4, y = positions
//   else   the keys of the blocks the call completes: the mean of 4 positions,
//          normalized, rotated by the block's first one, to `o` [block][128],
//          their scales to `s` [block] f32. Rows of earlier calls come from
//          `old` (`ix_old.glsl`). Grid: x = positions / 4 + 1
layout(local_size_x = 32) in;
layout(push_constant) uniform Pc { V4 x; V4 w; V4 lo; V4 hi; U1 o; uvec2 s; U1 pos; V4 old; uint n; };

void main() {
    uint l = gl_SubgroupInvocationID, p0 = pos.v[0];
#ifdef QUERY
    uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, p = p0 + t, to = t * 4u + h;
    uint at = t * 160u + h * 32u;
    vec4 a = x.v[at + l], b = l < 16u ? x.v[at + (l ^ 8u)] : vec4(0.0);
#else
    uint to = p0 / 4u + gl_WorkGroupID.x, p = to * 4u;
    if (p + 4u > p0 + n) { return; }
    vec4 a = vec4(0.0), b = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        bool before = p + j < p0;
        uint at = before ? ((p + j) & 15u) * 32u : (p + j - p0) * 160u + 128u;
        a += before ? old.v[at + l] : x.v[at + l];
        if (l < 16u) { b += before ? old.v[at + (l ^ 8u)] : x.v[at + (l ^ 8u)]; }
    }
    a *= 0.25;
    b *= 0.25;
#endif
    float r = inversesqrt(subgroupAdd(dot(a, a)) / 128.0 + EPS);
    a *= r * w.v[l];
    if (l < 16u) { a = rope(lo, hi, turn(lo, p), l, a, b * r * w.v[l ^ 8u]); }
    vec4 m4 = abs(a);
    float m = max(subgroupMax(max(max(m4.x, m4.y), max(m4.z, m4.w))), 1e-20);
    o.v[to * 32u + l] = pack32(i8vec4(roundEven(a * (127.0 / m))));
#ifdef QUERY
    if (l < 8u) { H1(s).v[to * 8u + l] = float16_t(l == (t & 7u) ? m / 127.0 * 4.0 : 0.0); }
#else
    if (l == 0u) { F1(s).v[to] = m / 127.0; }
#endif
}
