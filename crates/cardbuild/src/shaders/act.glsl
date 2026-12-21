#version 450
#include "common.glsl"
// Activations as int8 codes stand for them: y = round(x / s) s, with s = max |x| / 127 of each
// `b` values. Source and target may be the same.
// Grid: values / b.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 x; F1 y; uint b; };

shared float part[4];

void main() {
    uint o = GROUP * b;
    float m = 0.0;
    for (uint i = LANE; i < b; i += 128u) { m = max(m, abs(x.v[o + i])); }
    part[gl_SubgroupID] = subgroupMax(m);
    barrier();
    float s = max(max(part[0], part[1]), max(part[2], part[3])) / 127.0;
    for (uint i = LANE; i < b; i += 128u) { y.v[o + i] = s > 0.0 ? roundEven(x.v[o + i] / s) * s : 0.0; }
}
