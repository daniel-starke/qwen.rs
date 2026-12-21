#version 450
#include "common.glsl"
#include "dims.glsl"
// A sublayer's output `y` [n][2048], plus `r` if `two`, added to every
// stream of `x` with the weight 2 sigmoid(sum of the streams' parts / 4)
// (`norm.glsl`). Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; V4 y; V4 r; V4 part; uint two; };

void main() {
    uint t = gl_WorkGroupID.y, c = gl_WorkGroupID.x, i = gl_LocalInvocationID.x;
    float g = 0.0;
    [[unroll]] for (uint j = 0u; j < HC; j++) { g += part.v[t * HC + j][c]; }
    vec4 v = y.v[t * W4 + i];
    if (two != 0u) { v += r.v[t * W4 + i]; }
    x.v[(t * HC + c) * W4 + i] += v * (2.0 / (1.0 + exp(-0.25 * g)));
}
