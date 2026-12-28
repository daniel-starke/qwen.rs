#version 450
#include "common.glsl"
#include "dims.glsl"
// The delta-net's causal convolution over the projections `x` [n][64][128]
// (16 query, 16 key, 32 value heads), kernel `w` [8192][4], then silu; query
// and key heads are l2-normalized, the queries also divided by sqrt(128).
// `h` [3][8192]: the rows before the first. A subgroup is a head.
// With -DTREE the rows are a tree (`tree.glsl`): each follows those on its path.
// Grid: x = heads / 8, y = positions.
layout(local_size_x = 256) in;
#ifdef TREE
#include "tree.glsl"
layout(push_constant) uniform Pc { V4 x; V4 h; V4 w; V4 o; Tree tree; };
uint row(uint t, uint p) { return tree.path[t * 32u + p]; }
uint depth(uint t) { return tree.depth[t]; }
#else
layout(push_constant) uniform Pc { V4 x; V4 h; V4 w; V4 o; };
uint row(uint t, uint p) { return p; }
uint depth(uint t) { return t; }
#endif

void main() {
    uint t = gl_WorkGroupID.y, hd = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    uint i = hd * 32u + gl_SubgroupInvocationID;
    mat4 k = transpose(mat4(w.v[4u * i], w.v[4u * i + 1u], w.v[4u * i + 2u], w.v[4u * i + 3u]));
    vec4 a = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint p = depth(t) + j;
        a += k[j] * (p < 3u ? h.v[p * QKV4 + i] : x.v[row(t, p - 3u) * QKV4 + i]);
    }
    a /= 1.0 + exp(-a);
    if (hd < 32u) {
        a *= inversesqrt(subgroupAdd(dot(a, a)) + EPS);
        if (hd < 16u) { a *= inversesqrt(128.0); }
    }
    o.v[t * QKV4 + i] = a;
}
