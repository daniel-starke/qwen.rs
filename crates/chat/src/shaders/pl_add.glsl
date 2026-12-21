#version 450
#include "common.glsl"
#include "dims.glsl"
// Rows of W values: `x` += `y`, or with -DEMB `x` = the token embeddings `y`, f16.
// Grid: x = W / 1024, y = positions.
layout(local_size_x = 256) in;
#ifdef EMB
#define YB H4
#else
#define YB V4
#endif
layout(push_constant) uniform Pc { V4 x; YB y; };

void main() {
    uint at = (gl_WorkGroupID.y * W + gl_WorkGroupID.x * 1024u) / 4u + gl_LocalInvocationID.x;
#ifdef EMB
    x.v[at] = vec4(y.v[at]);
#else
    x.v[at] += y.v[at];
#endif
}
