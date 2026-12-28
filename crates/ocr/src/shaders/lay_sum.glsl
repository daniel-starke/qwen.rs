#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "fn.glsl"
// The sum of two maps `a` and `b` [h w][c] f16, each through its activation: `y` f16. With UP `b` is half as
// high and wide, and read between its pixels (bilinear, their centers on whole ones). `a` may be none.
// Grid: x, y = pixels, 32768 in x.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint ACTA = 0;
layout(constant_id = 1) const uint ACTB = 0;
layout(constant_id = 2) const bool UP = false;
layout(push_constant) uniform Pc { H4 a; H4 b; H4 y; uint h; uint w; uint c; };

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, n = c / 4u;
    if (t >= h * w) { return; }
    for (uint i = LANE; i < n; i += 64u) {
        vec4 s = uvec2(a) == uvec2(0u) ? vec4(0.0) : fn(vec4(a.v[t * n + i]), ACTA);
        if (UP) {
            ivec2 size = ivec2(h, w) / 2;
            vec2 p = max((vec2(t / w, t % w) + 0.5) * 0.5 - 0.5, 0.0);
            ivec2 lo = ivec2(p), hi = min(lo + 1, size - 1);
            vec2 f = p - vec2(lo);
#define AT(r, q) fn(vec4(b.v[uint((r) * size.y + (q)) * n + i]), ACTB)
            s += mix(mix(AT(lo.x, lo.y), AT(lo.x, hi.y), f.y), mix(AT(hi.x, lo.y), AT(hi.x, hi.y), f.y), f.x);
        } else {
            s += fn(vec4(b.v[t * n + i]), ACTB);
        }
        y.v[t * n + i] = f16vec4(s);
    }
}
