#version 450
#include "common.glsl"
// A page of keys and values (`pages.glsl`) from RAM to VRAM, without the rows from position `pos` +
// `n` on. A workgroup takes 64 KiB, whole rows or the scales of as many as that holds: smaller pieces
// do not fill the bus. `at`: the page's first position. Grid: x = the page's bytes / 64 KiB.
layout(local_size_x = 512) in;
layout(constant_id = 0) const uint HK = 4;
#include "pages.glsl"
layout(push_constant) uniform Pc { U4 x; U4 y; U1 pos; uint n; uint at; };
// rows of a workgroup
const uint RG = 65536u / DA;

void main() {
    uint g = gl_WorkGroupID.x, i = g * 4096u + gl_LocalInvocationID.x;
    if (g < 2u * ROWS / RG && at + g * RG % PG >= pos.v[0] + n) { return; }
    [[unroll]] for (uint j = 0u; j < 4096u; j += 512u) { y.v[i + j] = x.v[i + j]; }
}
