#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
// The routed experts' activation, once per token (`matbench expert`): the
// f32 input `[T][K]` in the order the int4 weights need (every 64 elements:
// the 32 even ones, then the 32 odd ones), as f16 (-DXF) or as int8 with one
// scale per token after a Hadamard transform. Grid: y, z = tokens.
#define K 2048u
layout(local_size_x = 512) in;
layout(set = 0, binding = 0, std430) readonly buffer X { float x[]; };
#ifdef XF
layout(set = 0, binding = 1, std430) writeonly buffer O { f16vec4 o[]; };
#else
layout(set = 0, binding = 1, std430) writeonly buffer O { uint o[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Ts { float ts[]; };
shared float mx[16];
#define SGS 16u
// The orthonormal Hadamard transform of the workgroup's SGS x 32 x 4 values:
// it spreads outliers, so that one int8 scale per row suffices. Its matrix
// does not change when rows and columns swap index bits alike, so it can run
// on the stored order (even, then odd elements per 64).
shared vec4 ex[SGS * 32u];
vec4 hadamard(vec4 v) {
    uint l = gl_SubgroupInvocationID, s = gl_SubgroupID;
    v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = vec4(v.xy + v.zw, v.xy - v.zw);
    [[unroll]] for (uint b = 1u; b < 32u; b <<= 1u) {
        vec4 o = subgroupShuffleXor(v, b);
        v = (l & b) == 0u ? v + o : o - v;
    }
    ex[s * 32u + l] = v;
    barrier();
    v = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < SGS; j++) {
        vec4 o = ex[j * 32u + l];
        v += (bitCount(j & s) & 1) == 0 ? o : -o;
    }
    return v * inversesqrt(float(SGS) * 128.0);
}
#endif
layout(push_constant) uniform Pc { uint n; };

void main() {
    uint t = gl_WorkGroupID.y + gl_WorkGroupID.z * 4096u, i = gl_LocalInvocationID.x;
    if (t >= n) { return; }
    uint g = (4u * i) & ~63u, p = (4u * i) & 63u;
    uint j = t * K + g + (p < 32u ? 2u * p : 2u * (p - 32u) + 1u);
    vec4 v = vec4(x[j], x[j + 2u], x[j + 4u], x[j + 6u]);
#ifdef XF
    o[t * (K / 4u) + i] = f16vec4(v);
#else
    v = hadamard(v);
    vec4 a = abs(v);
    mx[gl_SubgroupID] = subgroupMax(max(max(a.x, a.y), max(a.z, a.w)));
    barrier();
    float m = 1e-20;
    for (uint s = 0u; s < gl_NumSubgroups; s++) { m = max(m, mx[s]); }
    o[t * (K / 4u) + i] = pack32(i8vec4(roundEven(v * (127.0 / m))));
    if (i == 0u) { ts[t] = m / 127.0; }
#endif
}
