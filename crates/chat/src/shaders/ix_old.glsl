#version 450
#include "common.glsl"
// Keeps the key rows of the last 16 positions for the call that completes their
// block: `old` [16][128], position p in row p % 16, from the indexer's projection
// `x` [n][5][128]. A block needs up to 3 rows of earlier calls; the others are
// for a sequence that goes back by a call of a few positions. Grid: 1.
layout(local_size_x = 512) in;
layout(push_constant) uniform Pc { V4 x; V4 old; U1 pos; uint n; };

void main() {
    uint j = gl_LocalInvocationID.x / 32u, l = gl_LocalInvocationID.x % 32u;
    uint p0 = pos.v[0], back = (p0 + n - 1u - j) & 15u;
    if (back < n) { old.v[j * 32u + l] = x.v[(n - 1u - back) * 160u + 128u + l]; }
}
