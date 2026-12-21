#version 450
#include "../../../chat/src/shaders/common.glsl"
// Rounds [n][k] values to bf16's 8 significant bits, in place (the gate's float noise).
// With H they are f16, else f32.
// Grid: y = rows.
#ifdef H
#define T H1
#define E float16_t
#else
#define T F1
#define E float
#endif
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { T x; uint k; };

void main() {
    uint at = gl_WorkGroupID.y * k;
    for (uint i = LANE; i < k; i += 256u) {
        uint u = floatBitsToUint(float(x.v[at + i]));
        // to nearest, ties to even
        u += 0x7FFFu + ((u >> 16u) & 1u);
        x.v[at + i] = E(uintBitsToFloat(u & 0xFFFF0000u));
    }
}
