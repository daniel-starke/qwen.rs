#version 450
#include "common.glsl"
// The rows of positions `pos` to `pos` + `n` of a page of keys and values (`pages.glsl`) from its place
// in VRAM, which has all that the page has, to the one in RAM: whole blocks of 64 rows, as the heads'
// kernels would write the values byte by byte over the bus.
// Grid: x = 2 HK DA / 64 parts of 4 KiB of a block's keys and values, and one for its scales,
// y = blocks that n positions touch at most.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint HK = 4;
#include "pages.glsl"
layout(push_constant) uniform Pc { U4 x; U4 y; U1 pos; uint n; };
// parts of a head's keys, or values
const uint P = DA / 64u;

void main() {
    uint p = pos.v[0], b = p / 64u + gl_WorkGroupID.y, g = gl_WorkGroupID.x, i = LANE;
    if (b > (p + n - 1u) / 64u) { return; }
    b %= PG / 64u;
    if (g < 2u * HK * P) {
        uint at = (g / P * PG + b * 64u) * (DA / 16u) + g % P * 256u + i;
        y.v[at] = x.v[at];
    } else if (i < 2u * HK * 16u) {
        uint at = SCALES / 16u + i / 16u * (PG / 4u) + b * 16u + i % 16u;
        y.v[at] = x.v[at];
    }
}
