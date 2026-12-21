#version 450
#include "common.glsl"
#include "level.glsl"
#include "../../../chat/src/shaders/trellis.glsl"
// Every window's level as each kernel computes it, for a test against `quant::trellis::level`:
// `o` [4][4096], the encoder's `level`, the decoder's `pair` (low half, high half) and `four`
// (in byte lane `w` % 4). Grid: 16 workgroups.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { U1 o; };

int byte(uint v, uint i) { return int(v << (24u - 8u * i)) >> 24; }

void main() {
    uint w = GROUP * 256u + LANE, l = w % 4u;
    o.v[w] = uint(int(level(w)));
    o.v[4096u + w] = uint(byte(pair(w), 0u));
    o.v[8192u + w] = uint(byte(pair(w << 4u), 2u));
    o.v[12288u + w] = uint(byte(four((w & 255u) << (8u * l), (w >> 4u) << (8u * l)), l));
}
