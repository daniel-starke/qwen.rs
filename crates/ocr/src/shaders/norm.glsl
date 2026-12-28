#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "tile.glsl"
// The RMS norms around a layer's parts, rows of D. With POST the result `y` f32 of a part goes to the residual `r`
// f32, with POST 1 through its norm by `w` before; with PRE the residual goes through the next part's norm by `v`
// to `h` f16, whose first row is row `first` there.
//   OUT 0  rows
//   OUT 1  tiles (`tile.glsl`)
//   OUT 2  the same, and the sums of each 4 elements to `s` [][D / 4] f16 in tiles (`guess.glsl`)
// Grid: y = rows.
layout(local_size_x_id = 3) in;
layout(constant_id = 0) const uint D = 1536;
layout(constant_id = 1) const uint POST = 1;
layout(constant_id = 2) const bool PRE = true;
// D / 4
layout(constant_id = 3) const uint NL = 384;
layout(constant_id = 4) const uint OUT = 0;
layout(push_constant) uniform Pc { V4 y; V4 w; V4 r; V4 v; H4 h; H1 s; uint first; };
shared float part[NL / 32u];

// what brings the row, of which this lane has `a`, to a mean square of 1
float unit(vec4 a) {
    float q = subgroupAdd(dot(a, a));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = q; }
    barrier();
    q = 0.0;
    [[unroll]] for (uint g = 0u; g < NL / 32u; g++) { q += part[g]; }
    barrier();
    return inversesqrt(q / float(D) + EPS);
}

void main() {
    uint i = LANE, at = gl_WorkGroupID.y * NL + i;
    vec4 a = r.v[at];
    if (POST > 0u) {
        vec4 b = y.v[at];
        a += POST == 1u ? b * unit(b) * w.v[i] : b;
        r.v[at] = a;
    }
    if (PRE) {
        uint row = first + gl_WorkGroupID.y;
        a = a * unit(a) * v.v[i];
        h.v[OUT > 0u ? TILED(row, i, NL) : row * NL + i] = f16vec4(a);
        if (OUT == 2u) { s.v[(row & ~15u) * NL + (i >> 4u) * 256u + (row & 15u) * 16u + (i & 15u)] = float16_t(dot(a, vec4(1.0))); }
    }
}
