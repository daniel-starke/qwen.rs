#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
// Copies the experts of `ex_lists.glsl`'s `fetch`, from their
// addresses `from` in host memory to where the kernels look for them.
// Grid: x = pieces of 64 KiB, y = experts.
layout(local_size_x = 512) in;
layout(push_constant) uniform Pc { U1 fetch; Table from; Table tab; };

// uvec4 of an expert
const uint ALL = 3u * FE * (W / 32u);

void main() {
    uint e = fetch.v[gl_WorkGroupID.y];
    U4 a = U4(from.at[e]), b = U4(tab.at[e]);
    uint i = gl_WorkGroupID.x * 4096u + gl_LocalInvocationID.x;
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        uint at = i + j * 512u;
        // (the last piece may be a part of one)
        if (ALL % 4096u == 0u || at < ALL) { b.v[at] = a.v[at]; }
    }
}
