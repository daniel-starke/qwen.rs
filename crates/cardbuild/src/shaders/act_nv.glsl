#version 450
#include "common.glsl"
#extension GL_KHR_shader_subgroup_clustered : require
// Activations as NVFP4 stands for them (`cardbuild::muse::nvfp4::rounded`): rows of `k` values, a
// factor a row from its largest magnitude, an E4M3 scale for each 16 values, the values in E2M1.
// Source and target may be the same.
// Grid: rows.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 x; F1 y; uint k; };

shared float part[4];

// the nearest E4M3 value of v from 2^-9 to 448, of two as near the even one
float fp8(float v) {
    int e = max(int(floatBitsToUint(v) >> 23u) - 127, -6);
    float one = uintBitsToFloat(uint(e - 3 + 127) << 23u);
    return roundEven(v / one) * one;
}
// the same in E2M1
float fp4(float v) {
    float a = abs(v);
    a = a < 2.0 ? roundEven(a * 2.0) / 2.0 : a < 4.0 ? roundEven(a) : min(roundEven(a / 2.0) * 2.0, 6.0);
    return v < 0.0 ? -a : a;
}

void main() {
    uint o = GROUP * k;
    float m = 0.0;
    for (uint i = LANE; i < k; i += 128u) { m = max(m, abs(x.v[o + i])); }
    part[gl_SubgroupID] = subgroupMax(m);
    barrier();
    float g = max(max(max(part[0], part[1]), max(part[2], part[3])), 1e-12) / 2688.0;
    for (uint i = LANE; i < k; i += 128u) {
        float v = x.v[o + i] / g;
        float s = fp8(clamp(subgroupClusteredMax(abs(v), 16u) / 6.0, 1.0 / 512.0, 448.0));
        y.v[o + i] = fp4(v / s) * (s * g);
    }
}
