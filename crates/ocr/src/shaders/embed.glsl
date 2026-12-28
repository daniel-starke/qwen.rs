#version 450
#include "../../../chat/src/shaders/common.glsl"
// The embeddings of the tokens of a call: row t of `y` [n][1536] f32 is that of the token `ids`[`from`[t].x],
// from the table `t` [tokens][1536] f16. An entry of `ids` is as `pick.glsl` writes it.
// Grid: y = rows.
layout(local_size_x = 384) in;
layout(push_constant) uniform Pc { H4 table; V2U ids; V2U from; V4 y; };

void main() {
    uint t = gl_WorkGroupID.y, id = ids.v[from.v[t].x].x;
    y.v[t * 384u + LANE] = vec4(table.v[id * 384u + LANE]);
}
