#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "fn.glsl"
// A convolution of each channel by itself, T x T pixels: `x` [h w][c] f16, by `w` [T T][c] f32 and `b` [c], to
// `y` [ho wo][c] f16. ACT comes first.
// Grid: x, y = pixels, 32768 in x.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint T = 5;
layout(constant_id = 1) const uint ACT = 0;
layout(push_constant) uniform Pc { H4 x; V4 w; V4 b; H4 y; uint ho; uint wo; uint hi; uint wi; uint c; uint stride; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, n = c / 4u;
    if (t >= ho * wo) { return; }
    ivec2 p = ivec2(t / wo, t % wo) * int(stride) - int(T / 2u);
    for (uint i = LANE; i < n; i += 64u) {
        vec4 s = b.v[i];
        [[unroll]] for (uint k = 0u; k < T * T; k++) {
            ivec2 q = p + ivec2(k / T, k % T);
            if (all(greaterThanEqual(q, ivec2(0))) && q.x < int(hi) && q.y < int(wi)) {
                s += w.v[k * n + i] * fn(vec4(x.v[(uint(q.x) * wi + uint(q.y)) * n + i]), ACT);
            }
        }
        y.v[t * n + i] = f16vec4(s);
    }
}
