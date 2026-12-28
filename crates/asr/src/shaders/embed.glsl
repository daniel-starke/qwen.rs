#version 450
#include "../../../chat/src/shaders/common.glsl"
// The embeddings `x` [n][1024] f32 of the tokens of a call (`slots.glsl`), from the `table` [tokens][1024] f16;
// `last` has the best tokens of the call before (`pick.glsl`).
// Grid: y = rows.
#include "slots.glsl"
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { H4 table; U4 info; V4 x; V2U last; };

void main() {
    uint t = gl_WorkGroupID.y;
    uint token = info.v[t].w;
    if ((token & LAST) != 0u) { token = last.v[token & ~LAST].x; }
    x.v[t * 256u + LANE] = vec4(table.v[token * 256u + LANE]);
}
