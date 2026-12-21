#version 450
#include "common.glsl"
#include "dims.glsl"
// Keeps the last H rows [8192] of `h` (the rows before) and `x` [n] in `h`.
// With `keep`, the rows before go there, and with `back` too they are taken
// from there: `recur.glsl`.
// Grid: x = W / 512.
layout(local_size_x = 512) in;
layout(constant_id = 0) const uint H = 3;
layout(push_constant) uniform Pc { V4 x; V4 h; V4 keep; uint n; uint back; };

void main() {
    uint i = gl_WorkGroupID.x * 512u + gl_LocalInvocationID.x;
    bool kept = uvec2(keep) != uvec2(0u);
    vec4 old[H], r[H];
    [[unroll]] for (uint j = 0u; j < H; j++) {
        uint at = j * W + i;
        old[j] = back != 0u ? keep.v[at] : h.v[at];
        if (kept && back == 0u) { keep.v[at] = old[j]; }
    }
    [[unroll]] for (uint j = 0u; j < H; j++) {
        uint p = n + j;
        r[j] = p < H ? old[p] : x.v[(p - H) * W + i];
    }
    [[unroll]] for (uint j = 0u; j < H; j++) { h.v[j * W + i] = r[j]; }
}
