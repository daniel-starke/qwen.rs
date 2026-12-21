#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// Every token's weighted sum of its 8 experts' outputs (`matbench expert`).
// Grid: x = 2 halves of the 2048 columns, y, z = tokens.
layout(local_size_x = 256) in;
struct Ent { uint row; float w; };
layout(set = 0, binding = 0, std430) readonly buffer Dd { f16vec4 d[]; };
layout(set = 0, binding = 1, std430) readonly buffer En { Ent en[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Y { vec4 y[]; };
layout(push_constant) uniform Pc { uint n; };

void main() {
    uint t = gl_WorkGroupID.y + gl_WorkGroupID.z * 4096u;
    if (t >= n) { return; }
    uint i = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;
    vec4 s = vec4(0.0);
    [[unroll]] for (uint k = 0u; k < 8u; k++) {
        Ent e = en[t * 8u + k];
        s += e.w * vec4(d[e.row * 512u + i]);
    }
    y[t * 512u + i] = s;
}
