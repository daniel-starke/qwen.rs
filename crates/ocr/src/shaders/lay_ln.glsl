#version 450
#include "../../../chat/src/shaders/common.glsl"
// Layer norm of the rows `x` + `r` [n][256] f32 (`r` may be none), by the weight and then the bias in `w`.
// Grid: x, y = rows, 32768 in x.
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { V4 x; V4 r; V4 w; V4 y; uint n; };
shared float part[2];

float all(float a) {
    a = subgroupAdd(a);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = a; }
    barrier();
    a = part[0] + part[1];
    barrier();
    return a / 256.0;
}

void main() {
    uint t = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x, i = LANE;
    // (the grid's last row may have more groups than there are rows)
    bool there = t < n;
    vec4 v = there ? x.v[t * 64u + i] : vec4(0.0);
    if (there && uvec2(r) != uvec2(0u)) { v += r.v[t * 64u + i]; }
    v -= all(dot(v, vec4(1.0)));
    v = v * inversesqrt(all(dot(v, v)) + 1e-5) * w.v[i] + w.v[64u + i];
    if (there) { y.v[t * 64u + i] = v; }
}
