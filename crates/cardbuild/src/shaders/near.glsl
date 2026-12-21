#version 450
#include "common.glsl"
// How much the error of gate's and up's products counts for each of an expert's `t` tokens: the
// square of the activation's slope by them, times the token's weight `c`; every row sums
// to 1. `h` [t][2 fe]: the products, `v` [2 fe][ld] (zeros behind the tokens).
// Grid: 2 fe.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 h; F1 c; F1 v; uint t; uint fe; uint ld; };

shared float part[4];

void main() {
    uint r = GROUP, l = LANE, j = r % fe;
    if (r >= 2u * fe) { return; }
    float s = 0.0;
    for (uint i = l; i < ld; i += 128u) {
        float x = 0.0;
        if (i < t) {
            float g = h.v[i * 2u * fe + j], u = h.v[i * 2u * fe + fe + j], z = sigmoid(g);
            x = r < fe ? u * (z + g * z * (1.0 - z)) : g * z;
            x = x * x * c.v[i];
        }
        v.v[r * ld + i] = x;
        s += x;
    }
    part[gl_SubgroupID] = subgroupAdd(s);
    barrier();
    s = max(part[0] + part[1] + part[2] + part[3], 1e-30);
    for (uint i = l; i < ld; i += 128u) { v.v[r * ld + i] /= s; }
}
