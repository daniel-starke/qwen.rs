#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "keys.glsl"
#include "tile.glsl"
// The projections `x` [n][4096] f16 of the language model's attention: 16 query heads, 8 key heads, 8 value
// heads of 128. Channels 2 j and 2 j + 1 of queries and keys turn by a row of `cs` [][64], a cosine and a
// sine each. Keys and values go to their page: `info` [n] has where the sequence's pages start in `tab`, and
// the position there (none: a row without a token).
//   MANY  queries to `q` [16][all][128], keys and values to `k`, `v` [8][all][128] too (`dit_att.glsl`); each
//         row has its own of `cs`
//   else  queries to `q` [group][16][8][128] (`att0.glsl`); `info` has the group and in the upper half the
//         row there, and the position in time, whose row of `cs` it is
// The queries have the scores' 1 / sqrt(128) in them.
// Grid: x = 4, y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const bool MANY = false;
layout(push_constant) uniform Pc { H4 x; V4 cs; U4 info; V2U tab; H4 q; H4 k; H4 v; uint all; uint layer; };

void main() {
    uint t = gl_WorkGroupID.y, part = gl_WorkGroupID.x, h = LANE / 32u, d = LANE % 32u;
    vec4 a = vec4(x.v[t * 1024u + part * 256u + LANE]);
    uvec4 at = info.v[t];
    if (part < 3u) {
        vec4 c = cs.v[(MANY ? t : at.w) * 32u + d];
        a = a * c.xxzz + vec4(-a.y, a.x, -a.w, a.z) * c.yyww;
    }
    if (part < 2u) {
        a *= 0.0883883476;
        h += part * 8u;
        q.v[MANY ? (h * all + t) * 32u + d : (((at.z & 0xFFFFu) * 16u + h) * 8u + (at.z >> 16u)) * 32u + d] = f16vec4(a);
        return;
    }
    if (MANY) {
        uint to = (h * all + t) * 32u + d;
        if (part == 2u) { k.v[to] = f16vec4(a); } else { v.v[to] = f16vec4(a); }
    }
    if (at.y == ~0u) { return; }
    H4 page = H4(tab.v[at.x + at.y / PG]);
    uint to = layer * (VALS / 2u) + (part - 2u) * (VALS / 4u);
    page.v[to + h * PG * 32u + TILED(at.y % PG, d, 32u)] = f16vec4(a);
}
