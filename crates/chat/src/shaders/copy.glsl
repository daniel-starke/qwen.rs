#version 450
#include "common.glsl"
// `n` 16-byte words from `from` to `to`: logits from VRAM to host memory, whose
// writes over the bus are fast only in whole lines. Grid: x = n / 256, rounded up.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { U4 from; U4 to; uint n; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) {
        to.v[i] = from.v[i];
    }
}
