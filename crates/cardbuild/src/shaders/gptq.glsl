#version 450
#include "common.glsl"
// GPTQ's inner loop: the codes of `bs` (at most 128) columns from `i1` on of the rows of `w` [n][k],
// one column after the other, each error spread over the block's columns behind it. `u`
// [k][k]: the upper factor of the inverse Hessian, columns in the same order. The errors
// `e` [n][128] are what the columns behind the block still have to take.
// A subgroup computes a row. Grid: ceil(n / 4).
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 w; F1 q; F1 e; F1 u; F1 s; uint n; uint k; uint i1; uint bs; float lo; float hi; };

void main() {
    uint row = GROUP * 4u + gl_SubgroupID, l = gl_SubgroupInvocationID;
    if (row >= n) { return; }
    float sc = s.v[row];
    vec4 v;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint c = j * 32u + l;
        v[j] = c < bs ? w.v[row * k + i1 + c] : 0.0;
    }
    for (uint i = 0u; i < bs; i++) {
        uint j = i >> 5u;
        float x = subgroupAdd(l == (i & 31u) ? v[j] : 0.0);
        float code = clamp(roundEven(x / sc), lo, hi);
        uint at = (i1 + i) * k + i1;
        float err = (x - code * sc) / u.v[at + i];
        if (l == (i & 31u)) {
            q.v[row * k + i1 + i] = code;
            e.v[row * 128u + i] = err;
        }
        for (uint b = j; b < 4u; b++) {
            uint c = b * 32u + l;
            if (c >= i && c < bs) { v[b] -= err * u.v[at + c]; }
        }
    }
}
