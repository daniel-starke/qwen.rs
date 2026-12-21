#version 450
#include "common.glsl"
// p [k][k] = f p, then `ridge` times the mean of its diagonal before that added to the diagonal.
// Grid: 1.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 p; uint k; float f; float ridge; };

shared float part[4];

void main() {
    uint l = LANE;
    float s = 0.0;
    for (uint i = l; i < k; i += 128u) { s += p.v[i * (k + 1u)]; }
    part[gl_SubgroupID] = subgroupAdd(s);
    barrier();
    float d = (part[0] + part[1] + part[2] + part[3]) / float(k) * ridge;
    if (f != 1.0) { for (uint i = l; i < k * k; i += 128u) { p.v[i] *= f; } }
    barrier();
    for (uint i = l; i < k; i += 128u) { p.v[i * (k + 1u)] += d; }
}
