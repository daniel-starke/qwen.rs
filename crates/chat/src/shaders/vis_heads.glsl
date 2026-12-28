#version 450
#include "common.glsl"
// One projection of the attention in Muse-Glimmer's vision tower, `x` [n][16][96] f16, as `dit_att.glsl`
// takes it: `y` [16][all][96] f16, of which these are `n` rows. WHAT: 0 the values as they are; 1 the
// keys, which turn; 2 the queries, which turn and have the scores' 1 / sqrt(96) in them.
// Channel j turns with j + 48, the first 24 of these pairs by the patch's column, the others by its row:
// `places` [n] has both, the row in the upper half, and `turns` [place][2][24] cosines and sines.
// Grid: y = rows.
layout(local_size_x = 384) in;
layout(constant_id = 0) const uint WHAT = 0;
layout(push_constant) uniform Pc { H4 x; H4 y; U1 places; V4 turns; uint all; };

void main() {
    uint t = gl_WorkGroupID.y, h = LANE / 24u, d = LANE % 24u, at = t * 384u + h * 24u;
    vec4 v = vec4(x.v[at + d]);
    if (WHAT > 0u) {
        uint p = places.v[t], j = d % 12u;
        uint c = (j < 6u ? p & 0xFFFFu : p >> 16u) * 12u + j % 6u;
        // the other channel of each pair, with the sign its sine has
        vec4 o = vec4(x.v[at + (d < 12u ? d + 12u : d - 12u)]);
        v = v * turns.v[c] + (d < 12u ? -o : o) * turns.v[c + 6u];
        if (WHAT == 2u) { v *= 0.1020620726; }
    }
    y.v[(h * all + t) * 24u + d] = f16vec4(v);
}
