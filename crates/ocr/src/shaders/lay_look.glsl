#version 450
#include "../../../chat/src/shaders/common.glsl"
// Each query looks at 12 places of the page: 4 on each of the maps of 100, 50 and 25 pixels a side, whose
// pixels are one after the other in `v` [13125][256] f32, 8 heads of 32 each at places of its own. A place is
// the middle of the query's box `ref` (x, y, width, height) and an offset `off` [n][8][3][4][2] in eighths of
// its size, read between the pixels, 0 outside. `o` [n][256]: the sum by the softmax of `att` [n][8][12].
// Grid: y = queries.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 v; V2 off; F1 att; V4 ref; V4 o; };

void main() {
    uint t = gl_WorkGroupID.y, h = LANE / 8u, i = LANE;
    vec4 box = ref.v[t], s = vec4(0.0);
    float top = -1e30, sum = 0.0;
    [[unroll]] for (uint p = 0u; p < 12u; p++) { top = max(top, att.v[(t * 8u + h) * 12u + p]); }
    [[unroll]] for (uint p = 0u; p < 12u; p++) {
        uint level = p / 4u;
        int side = 100 >> level;
        uint first = level == 0u ? 0u : level == 1u ? 10000u : 12500u;
        vec2 at = (box.xy + off.v[(t * 8u + h) * 12u + p] * box.zw * 0.125) * float(side) - 0.5;
        // (far outside is outside)
        vec2 lo = floor(clamp(at, -2.0, float(side) + 1.0)), f = clamp(at, -2.0, float(side) + 1.0) - lo;
        vec4 u = vec4(0.0);
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            ivec2 d = ivec2(c & 1u, c >> 1u), q = ivec2(lo) + d;
            if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, ivec2(side)))) {
                vec2 g = mix(1.0 - f, f, vec2(d));
                u += g.x * g.y * v.v[(first + uint(q.y * side + q.x)) * 64u + i];
            }
        }
        float w = exp(att.v[(t * 8u + h) * 12u + p] - top);
        sum += w;
        s += w * u;
    }
    o.v[t * 64u + i] = s / sum;
}
