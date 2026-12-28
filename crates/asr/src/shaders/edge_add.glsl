#version 450
#include "../../../chat/src/shaders/common.glsl"
// What the head for the words' edges starts from: to `x` [n][256] f32, made of the features, comes what is heard at
// the time, `a` [n / 8][256] f32, and which of the eight frames of that it is, by `places` [8][256].
// Grid: y = rows.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; V4 a; V4 places; };

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    x.v[t * 64u + i] += a.v[t / 8u * 64u + i] + places.v[t % 8u * 64u + i];
}
