#version 450
#include "../../../chat/src/shaders/common.glsl"
// From the rows' figures `x` [n] (`edge_mean.glsl`) those of all rows, to `y`: the mean, and 1 / the deviation.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V2 x; V2 y; uint n; };
shared float part[8];

float mean(float v) {
    v = subgroupAdd(v);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = v; }
    barrier();
    v = 0.0;
    [[unroll]] for (uint g = 0u; g < 8u; g++) { v += part[g]; }
    barrier();
    return v / float(n);
}

void main() {
    float s = 0.0;
    for (uint i = LANE; i < n; i += 256u) { s += x.v[i].x; }
    float m = mean(s);
    s = 0.0;
    for (uint i = LANE; i < n; i += 256u) {
        vec2 r = x.v[i];
        s += r.y + (r.x - m) * (r.x - m);
    }
    s = mean(s);
    if (LANE == 0u) { y.v[0] = vec2(m, inversesqrt(s + 1e-5)); }
}
