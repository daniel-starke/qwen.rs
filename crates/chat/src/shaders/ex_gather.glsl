#version 450
#include "common.glsl"
#include "dims.glsl"
// The int8 activations [2048] of each row of `ex_lists.glsl`'s `src`, zeros for
// padding, in the order the int4 weights want: of every 64 elements the 32 even
// ones, then the odd ones. Their scales too. Grid: y = rows, an
// invocation for 16 elements.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { U4 x; F1 ts; U1 src; U4 o; F1 tr; };

// every second byte of two words
uint second(uint a, uint b, uint s) {
    uvec2 v = (uvec2(a, b) >> s) & 0x00FF00FFu;
    v = (v | (v >> 8u)) & 0xFFFFu;
    return v.x | (v.y << 16u);
}

void main() {
    uint r = gl_WorkGroupID.y, i = gl_LocalInvocationID.x, t = src.v[r];
    uvec4 v = uvec4(0u);
    if (t != ~0u) {
        uint at = t * (W / 16u) + (i & ~3u) + (i & 1u) * 2u, s = (i & 2u) * 4u;
        uvec4 a = x.v[at], b = x.v[at + 1u];
        v = uvec4(second(a.x, a.y, s), second(a.z, a.w, s), second(b.x, b.y, s), second(b.z, b.w, s));
    }
    o.v[r * (W / 16u) + i] = v;
    if (i == 0u) { tr.v[r] = t == ~0u ? 0.0 : ts.v[t]; }
}
