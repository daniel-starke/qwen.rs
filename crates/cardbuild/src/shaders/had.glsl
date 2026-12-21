#version 450
#include "common.glsl"
// The orthonormal Walsh-Hadamard transform of `n` rows of K values, each block of B values by
// itself, its own inverse. The source is bf16 with BF, else it may be the target.
// Grid: the rows.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint K = 2048;
layout(constant_id = 1) const bool BF = false;
layout(constant_id = 2) const uint B = 2048;
layout(push_constant) uniform Pc { F1 x; F1 y; uint n; };

shared float s[K];

void main() {
    uint row = GROUP, l = LANE;
    if (row >= n) { return; }
    for (uint i = l; i < K; i += 128u) {
        s[i] = BF ? bf16(S1(uvec2(x)).v[row * K + i]) : x.v[row * K + i];
    }
    for (uint h = 1u; h < B; h *= 2u) {
        barrier();
        for (uint i = l; i < K / 2u; i += 128u) {
            uint j = (i & ~(h - 1u)) * 2u + (i & (h - 1u));
            float a = s[j], b = s[j + h];
            s[j] = a + b;
            s[j + h] = a - b;
        }
    }
    barrier();
    float f = 1.0 / sqrt(float(B));
    for (uint i = l; i < K; i += 128u) { y.v[row * K + i] = s[i] * f; }
}
