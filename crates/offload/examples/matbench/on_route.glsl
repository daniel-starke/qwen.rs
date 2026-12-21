#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
// One token's routing (`matbench token`): the 8 best of 256 logits, their
// softmax weights renormalized over the 8, and where each expert's weights
// are: the address `loc` has for it. The scales go by the expert's number.
layout(local_size_x = 256) in;
struct Pick { uvec2 at; uint id; float w; };
layout(set = 0, binding = 0, std430) readonly buffer Lg { float lg[]; };
layout(set = 0, binding = 1, std430) readonly buffer Lo { uvec2 loc[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Pk { Pick pick[]; };
layout(push_constant) uniform Pc { uint layer; };
shared float v[256];
shared float top[8];

void main() {
    uint i = gl_LocalInvocationID.x;
    float a = lg[layer * 256u + i];
    v[i] = a;
    barrier();
    uint rank = 0u;
    for (uint j = 0u; j < 256u; j++) { rank += uint(v[j] > a || (v[j] == a && j < i)); }
    if (rank < 8u) { top[rank] = a; }
    barrier();
    if (rank < 8u) {
        float s = 0.0;
        for (uint j = 0u; j < 8u; j++) { s += exp(top[j] - a); }
        pick[layer * 8u + rank] = Pick(loc[layer * 256u + i], i, 1.0 / s);
    }
}
