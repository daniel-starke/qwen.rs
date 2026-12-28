#version 450
#include "common.glsl"
#include "dims.glsl"
// The DFlash2 drafter's convolution around a sublayer, over the positions of one block: a position
// and the one before it, with static taps `base` [2][2][W] and each position's own, `taps`
// [n][2][2][W / 16], a tap for 16 channels. `half_` 0 is before the sublayer, 1 behind it.
// With `add` the result is added to `y`.
// Grid: x = W / (4 VEC), y = positions.
#ifndef VEC
#define VEC 256u
#endif
layout(local_size_x = VEC) in;
layout(push_constant) uniform Pc { V4 h; F1 taps; V4 base; V4 y; uint half_; uint add; };

void main() {
    uint t = gl_WorkGroupID.y, i = gl_WorkGroupID.x * VEC + gl_LocalInvocationID.x;
    const uint G = W / 16u;
    vec4 a = vec4(0.0);
    [[unroll]] for (uint o = 0u; o < 2u; o++) {
        if (o > t) { break; }
        uint s = 2u * half_ + o;
        a += (base.v[s * W4 + i] + taps.v[(t * 4u + s) * G + i / 4u]) * h.v[(t - o) * W4 + i];
    }
    uint at = t * W4 + i;
    y.v[at] = add != 0u ? y.v[at] + a : a;
}
