#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
// The down matrix's activation as int8 with a scale per row (`matbench
// expert`), after a Hadamard transform. Grid: y, z = rows of 512.
layout(local_size_x = 128) in;
layout(set = 0, binding = 0, std430) readonly buffer H { f16vec4 h[]; };
layout(set = 0, binding = 1, std430) writeonly buffer O { uint o[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint n; };
shared float mx[4];
#define SGS 4u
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

void main() {
    uint r = gl_WorkGroupID.y + gl_WorkGroupID.z * 4096u, i = gl_LocalInvocationID.x;
    if (r >= n) { return; }
    vec4 v = hadamard(vec4(h[r * 128u + i])), a = abs(v);
    mx[gl_SubgroupID] = subgroupMax(max(max(a.x, a.y), max(a.z, a.w)));
    barrier();
    float m = max(max(max(mx[0], mx[1]), max(mx[2], mx[3])), 1e-20);
    o[r * 128u + i] = pack32(i8vec4(roundEven(v * (127.0 / m))));
    if (i == 0u) { ts[r] = m / 127.0; }
}
