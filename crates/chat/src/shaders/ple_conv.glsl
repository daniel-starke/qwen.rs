#version 450
#include "common.glsl"
#include "dims.glsl"
// The n-gram embedding's last step: the gated value and silu of the causal
// convolution of `r` (`ple.glsl`'s output), kernel `w` [8192][4] with 3
// positions between its taps, added to the streams. `h` [9][8192]: the rows
// before the first. Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; V4 val; F1 g; V4 r; V4 h; V4 w; };

void main() {
    uint t = gl_WorkGroupID.y, c = gl_WorkGroupID.x, i = c * W4 + gl_LocalInvocationID.x;
    mat4 k = transpose(mat4(w.v[4u * i], w.v[4u * i + 1u], w.v[4u * i + 2u], w.v[4u * i + 3u]));
    vec4 a = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint p = t + 3u * j;
        a += k[j] * (p < 9u ? h.v[p * W + i] : r.v[(p - 9u) * W + i]);
    }
    a /= 1.0 + exp(-a);
    x.v[t * W + i] += a + g.v[t * HC + c] * val.v[t * W4 + gl_LocalInvocationID.x];
}
