#version 450
#include "common.glsl"
// The keys and values of block `list` [x].x from host memory `kr`, `vr` to slot
// `list` [x].y of the cache, behind the ring of `win` blocks. Grid: x = copies.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V2U list; U4 kr; U4 vr; U4 k; U4 v; uint win; };

void main() {
    uvec2 c = list.v[gl_WorkGroupID.x];
    uint i = gl_LocalInvocationID.x, from = c.x * 256u + i, to = (win + c.y) * 256u + i;
    k.v[to] = kr.v[from];
    v.v[to] = vr.v[from];
}
