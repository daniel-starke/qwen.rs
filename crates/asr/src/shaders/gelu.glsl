#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "../../../ocr/src/shaders/fn.glsl"
// `y` [n][256] f16 = gelu(`x` f32).
// Grid: y = rows.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; H4 y; };

void main() {
    uint i = gl_WorkGroupID.y * 64u + LANE;
    y.v[i] = f16vec4(fn(x.v[i], GELU));
}
