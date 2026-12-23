#version 450
#include "../../../chat/src/shaders/common.glsl"
// The end of a convolution of two outputs and K x K taps whose products by tap are there: `z` [h][w][128]
// f16, of which the channels 2 t and 2 t + 1 are what the pixel adds to both outputs of the one that
// has it as its tap t (`conv.glsl` over single pixels). To `y` [h][w] vec2 f16, plus the bias `b`; what
// lies outside of the map is zero.
// Grid: x = w / 256, y = h.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 7;
layout(push_constant) uniform Pc { H2 z; F1 b; H2 y; uint h; uint w; };

void main() {
    int py = int(gl_WorkGroupID.y), px = int(gl_WorkGroupID.x * 256u + LANE);
    vec2 s = vec2(b.v[0], b.v[1]);
    [[unroll]] for (uint dy = 0u; dy < K; dy++) {
        int qy = py + int(dy) - int(K / 2u);
        vec2 line[K];
        [[unroll]] for (uint dx = 0u; dx < K; dx++) {
            int qx = px + int(dx) - int(K / 2u);
            bool there = qy >= 0 && qy < int(h) && qx >= 0 && qx < int(w);
            line[dx] = there ? vec2(z.v[uint(qy * int(w) + qx) * 64u + dy * K + dx]) : vec2(0.0);
        }
        [[unroll]] for (uint dx = 0u; dx < K; dx++) { s += line[dx]; }
    }
    y.v[uint(py) * w + uint(px)] = f16vec2(s);
}
