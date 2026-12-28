#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "fn.glsl"
// The pixels under a convolution as rows for its matrix: row t of `y` [ho wo][K] f16 has the T x T pixels
// that output pixel t sees, of C channels each, the pixels row by row. This is one of the maps whose channels
// are side by side, `x` [h w][cs] f16 with `c` channels, which go to channels `at` on; the last one fills the
// rows up to K with zeros. Pixels outside of the map are 0. ACT comes first.
//   MODE 1  a pixel is the largest of the 2 x 2 from it on
//   MODE 2  a map of twice the size, each pixel four times
// Grid: x, y = rows, 32768 in x.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint T = 3;
layout(constant_id = 1) const uint ACT = 0;
layout(constant_id = 2) const uint MODE = 0;
layout(push_constant) uniform Pc { H4 x; H4 y; uint ho; uint wo; uint h; uint w; uint c; uint cs; uint at; uint C; uint K; uint stride; uint pad; uint last; };

vec4 pixel(ivec2 p, uint i) {
    if (MODE == 2u) { p >>= 1; }
    if (any(lessThan(p, ivec2(0))) || p.x >= int(h) || p.y >= int(w)) { return vec4(0.0); }
    return fn(vec4(x.v[(uint(p.x) * w + uint(p.y)) * (cs / 4u) + i]), ACT);
}

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
    if (t >= ho * wo) { return; }
    ivec2 p = ivec2(t / wo, t % wo) * int(stride) - int(pad);
    uint row = t * (K / 4u), n = c / 4u;
    for (uint i = LANE; i < T * T * n; i += 64u) {
        uint tap = i / n, e = i % n;
        ivec2 q = p + ivec2(tap / T, tap % T);
        vec4 v = pixel(q, e);
        // (around the pooled map are zeros too, not the largest of what a border pixel would reach)
        if (MODE == 1u && all(greaterThanEqual(q, ivec2(0)))) {
            v = max(max(v, pixel(q + ivec2(0, 1), e)), max(pixel(q + ivec2(1, 0), e), pixel(q + ivec2(1, 1), e)));
        }
        y.v[row + tap * (C / 4u) + at / 4u + e] = f16vec4(v);
    }
    if (last != 0u) {
        for (uint i = T * T * (C / 4u) + LANE; i < K / 4u; i += 64u) { y.v[row + i] = f16vec4(0.0); }
    }
}
