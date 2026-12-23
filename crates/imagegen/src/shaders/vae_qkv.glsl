#version 450
#include "../../../chat/src/shaders/common.glsl"
// The rows of the VAE's attention (`vae_att.glsl`): `x` [n][3][c] f32 (queries, keys, values)
// to `q`, `k`, `v` [n][c] f16, the queries times 1 / sqrt(c), and rows of zeros up to the grid's.
// `c` is a multiple of 4.
// Grid: x = c / 1024, y = rows.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 x; H4 q; H4 k; H4 v; uint n; uint c; };

void main() {
    uint c4 = c / 4u, i = gl_WorkGroupID.x * 256u + LANE, t = gl_WorkGroupID.y;
    if (i >= c4) { return; }
    uint at = t * 3u * c4 + i, to = t * c4 + i;
    bool on = t < n;
    q.v[to] = f16vec4(on ? x.v[at] * inversesqrt(float(c)) : vec4(0.0));
    k.v[to] = f16vec4(on ? x.v[at + c4] : vec4(0.0));
    v.v[to] = f16vec4(on ? x.v[at + 2u * c4] : vec4(0.0));
}
