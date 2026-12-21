#version 450
// The activation rows of every expert's tokens, side by side (`matbench
// expert`): row i of the output is row src[i] of the input, or zeros for
// ~0 (an expert's rows are padded to 16). PART uvec4 a workgroup.
// Grid: x = row bytes / (16 * 128), y, z = rows.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint PARTS = 1;
layout(set = 0, binding = 0, std430) readonly buffer X { uvec4 x[]; };
layout(set = 0, binding = 1, std430) writeonly buffer O { uvec4 o[]; };
layout(set = 0, binding = 2, std430) readonly buffer Src { uint src[]; };
layout(set = 0, binding = 3, std430) readonly buffer Ts { float ts[]; };
layout(set = 0, binding = 4, std430) writeonly buffer To { float tr[]; };
layout(push_constant) uniform Pc { uint n; };

void main() {
    uint r = gl_WorkGroupID.y + gl_WorkGroupID.z * 4096u;
    if (r >= n) { return; }
    uint i = gl_WorkGroupID.x * 128u + gl_LocalInvocationID.x, t = src[r];
    bool pad = t == ~0u;
    o[r * PARTS * 128u + i] = pad ? uvec4(0u) : x[(pad ? 0u : t) * PARTS * 128u + i];
    if (i == 0u) { tr[r] = pad ? 0.0 : ts[t]; }
}
