#version 450
#include "common.glsl"
#include "dims.glsl"
// The delta-net's update and decay rates per position and value head,
// [n][32] (beta, g), from its two small projections.
// Grid: y = positions. An invocation is a head.
layout(local_size_x_id = 0) in;
layout(push_constant) uniform Pc { F1 a; F1 b; F1 bias; F1 coef; V2 o; };

void main() {
    uint h = gl_LocalInvocationID.x, at = gl_WorkGroupID.y * HV + h;
    if (HV % 32u != 0u && h >= HV) { return; }
    float x = a.v[at] + bias.v[h];
    // ln(1 + e^x), whose small values log() loses
    float e = exp(min(x, 20.0));
    float s = x > 20.0 ? x : x < -5.0 ? e * (1.0 - e * (0.5 - e / 3.0)) : log(1.0 + e);
    o.v[at] = vec2(1.0 / (1.0 + exp(-b.v[at])), exp(coef.v[h] * s));
}
