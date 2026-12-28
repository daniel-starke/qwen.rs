#version 450
#include "../../../chat/src/shaders/common.glsl"
// The boxes `ref` [n] moved by `d` [n][4] f32, which adds to the logits of their numbers: `y`.
// Grid: y = queries.
layout(local_size_x = 1) in;
layout(push_constant) uniform Pc { V4 ref; V4 d; V4 y; };

void main() {
    uint t = gl_WorkGroupID.y;
    vec4 r = clamp(ref.v[t], 0.0, 1.0);
    r = log(max(r, 1e-5) / max(1.0 - r, 1e-5)) + d.v[t];
    y.v[t] = 1.0 / (1.0 + exp(-r));
}
