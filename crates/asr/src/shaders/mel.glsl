#version 450
#include "../../../chat/src/shaders/common.glsl"
// The first two convolutions over the features `x` [h][128] f32, both of 3 x 3 pixels and every second one of each
// direction: the first one from the features to 256 channels by `w` [9][256] and `b` [256] f32, then silu, and the
// second one channel by channel by `w2` and `b2` of the same form, to `y` [ho 32][256] f16. A pixel of the result
// computes the nine of the first one that it wants again: that is little next to their way through the memory.
// `m`: rows of the first one's result.
// Grid: x, y = pixels, 32768 in x.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { F1 x; V4 w; V4 b; V4 w2; V4 b2; H4 y; uint h; uint m; uint ho; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, i = LANE;
    if (t >= ho * 32u) { return; }
    // the first pixel in the first one's result, and in the features
    ivec2 p = ivec2(t / 32u, t % 32u) * 2 - 1, q = p * 2 - 1;
    float a[7][7];
    [[unroll]] for (int r = 0; r < 7; r++) {
        [[unroll]] for (int c = 0; c < 7; c++) {
            ivec2 e = q + ivec2(r, c);
            a[r][c] = all(greaterThanEqual(e, ivec2(0))) && e.x < int(h) && e.y < 128 ? x.v[uint(e.x) * 128u + uint(e.y)] : 0.0;
        }
    }
    vec4 w1[9], bias = b.v[i], s = b2.v[i];
    [[unroll]] for (uint k = 0u; k < 9u; k++) { w1[k] = w.v[k * 64u + i]; }
    [[unroll]] for (int r = 0; r < 3; r++) {
        [[unroll]] for (int c = 0; c < 3; c++) {
            ivec2 e = p + ivec2(r, c);
            if (any(lessThan(e, ivec2(0))) || e.x >= int(m) || e.y >= 64) { continue; }
            vec4 v = bias;
            [[unroll]] for (int k = 0; k < 9; k++) { v += w1[k] * a[2 * r + k / 3][2 * c + k % 3]; }
            s += w2.v[uint(r * 3 + c) * 64u + i] * (v / (1.0 + exp(-v)));
        }
    }
    y.v[t * 64u + i] = f16vec4(s);
}
