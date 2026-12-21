#version 450
#include "../../../chat/src/shaders/common.glsl"
// The orthonormal Walsh-Hadamard transform of each B elements of the f16 rows `x` [n][K], in
// place. B is a power of 4 from 256 to 4096 that divides K.
// Grid: x = K / B, y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint B = 4096;
layout(push_constant) uniform Pc { H1 x; };
shared float s[B];

void main() {
    uint at = gl_WorkGroupID.y * K + gl_WorkGroupID.x * B, l = LANE;
    // (exact: B is a power of 4)
    float f = ldexp(1.0, -int(findMSB(B) / 2u));
    // (radix 4)
    [[unroll]] for (uint m = 0u; m < B / 256u; m++) { s[l + m * 256u] = float(x.v[at + l + m * 256u]) * f; }
    [[dont_unroll]] for (uint h = 1u; h < B; h *= 4u) {
        barrier();
        [[unroll]] for (uint m = 0u; m < (B + 1023u) / 1024u; m++) {
            uint i = l + m * 256u, j = (i & ~(h - 1u)) * 4u + (i & (h - 1u));
            if (i < B / 4u) {
                float a = s[j], b = s[j + h], c = s[j + 2u * h], d = s[j + 3u * h];
                float p = a + b, q = a - b, r = c + d, t = c - d;
                s[j] = p + r;
                s[j + h] = q + t;
                s[j + 2u * h] = p - r;
                s[j + 3u * h] = q - t;
            }
        }
    }
    barrier();
    [[unroll]] for (uint m = 0u; m < B / 256u; m++) { x.v[at + l + m * 256u] = float16_t(s[l + m * 256u]); }
}
