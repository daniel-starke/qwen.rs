#version 450
#include "common.glsl"
// The projections of the vision tower's attention, `x` [n][3][16][80] f16 with
// heads of 72, as `vis_att.glsl` takes them: `q`, `k`, `v` [16][n][80] f16.
// Queries and keys turn by `cs` [n][2][36], cosines and sines (channel j with
// j + 36), and the queries have the scores' 1 / sqrt(72) in them.
//   v[72] = 1: the values' products then end with the sum of the weights
//   q[73] = 1, k[73] = 0, but -6e4 in the rows from `n` on that fill up the last
//   tile, whose weights are 0 so
// Grid: y = rows.
layout(local_size_x = 320) in;
layout(push_constant) uniform Pc { H4 x; V4 cs; H4 q; H4 k; H4 v; uint n; uint all; };

void main() {
    uint t = gl_WorkGroupID.y, h = LANE / 20u, d = LANE % 20u;
    uint to = (h * all + t) * 20u + d;
    vec4 a = vec4(0.0), b = vec4(0.0), c = vec4(0.0);
    if (t < n && d < 18u) {
        uint at = t * 960u + h * 20u, j = d % 9u;
        vec4 co = cs.v[t * 18u + j], si = cs.v[t * 18u + 9u + j];
        // the other channel of each pair, with the sign its sine has
        uint e = d < 9u ? d + 9u : d - 9u;
        if (d < 9u) { si = -si; }
        a = (vec4(x.v[at + d]) * co + vec4(x.v[at + e]) * si) * 0.1178511302;
        b = vec4(x.v[at + 320u + d]) * co + vec4(x.v[at + 320u + e]) * si;
        c = vec4(x.v[at + 640u + d]);
    } else if (d == 18u) {
        a.y = 1.0;
        b.y = t < n ? 0.0 : -6e4;
        c.x = t < n ? 1.0 : 0.0;
    }
    q.v[to] = f16vec4(a);
    k.v[to] = f16vec4(b);
    v.v[to] = f16vec4(c);
}
