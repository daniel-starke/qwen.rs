#version 450
#include "common.glsl"
#include "tn_code.glsl"
// A ternary matrix [rows][k] of a GGUF (TQ1_0) to the order of `tn_code.glsl`, its columns whose bit
// in `neg` is set with the other sign. Rows from `v0` on are value heads of 128 that the file has in
// tiled order: here head g is that of key head g / rep, the (g % rep)-th.
// Grid: x = k / 512, y = rows / 16. SCALES: the block scales instead, f16 [k / 256][rows];
// x = k / 256, y = rows / 32.
layout(local_size_x = 32) in;
layout(constant_id = 0) const bool SCALES = false;
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer U2 { uint16_t v[]; };
layout(push_constant) uniform Pc { Bytes raw; U1 neg; U1 w; U2 d; uint k; uint rows; uint v0; uint rep; };
const uint BLOCK = 54u;

uint from(uint r) {
    if (r < v0) { return r; }
    uint g = (r - v0) / 128u;
    return v0 + ((g % rep) * 16u + g / rep) * 128u + (r - v0) % 128u;
}

// weight e of block b of the file's row r, + 1
uint trit(uint r, uint b, uint e) {
    const uint pow3[5] = uint[](1u, 3u, 9u, 27u, 81u);
    uvec2 at = e < 160u ? uvec2(e % 32u, e / 32u) : e < 240u ? uvec2(32u + e % 16u, (e - 160u) / 16u) : uvec2(48u + e % 4u, (e - 240u) / 4u);
    uint c = (uint(raw.v[(r * (k / 256u) + b) * BLOCK + at.x]) * pow3[at.y]) & 0xFFu;
    uint t = (c * 3u) >> 8u, i = b * 256u + e;
    return (neg.v[i / 32u] >> (i % 32u) & 1u) != 0u ? 2u - t : t;
}

void main() {
    uint l = gl_LocalInvocationID.x, x = gl_WorkGroupID.x, y = gl_WorkGroupID.y;
    if (SCALES) {
        uint r = y * 32u + l, at = (from(r) * (k / 256u) + x) * BLOCK + 52u;
        d.v[x * rows + r] = uint16_t(uint(raw.v[at]) | uint(raw.v[at + 1u]) << 8u);
        return;
    }
    uint r[2] = uint[](from(y * 16u + l / 4u), from(y * 16u + l / 4u + 8u));
    uint to = (y * (k / 512u) + x) * PAIR * 4u, two = 0u;
    // byte j's digits
    uint five[48];
    for (uint j = 0u; j < 48u; j++) { five[j] = 0u; }
    for (uint be = 0u; be < 2u; be++) {
        for (uint i = 0u; i < 128u; i++) {
            // product m, byte q of its 16
            uint m = i / 16u, q = i % 16u, e = 4u * m + q / 4u;
            uint t = trit(r[q / 8u], 2u * x + be, 32u * m + 4u * (l % 4u) + q % 4u + (q % 8u >= 4u ? 16u : 0u));
            if (e < 30u) {
                uint j = ((30u * be + e) / 5u) * 4u + q % 4u;
                // (the words come in order: the first digit is the highest)
                five[j] = five[j] * 3u + t;
            } else {
                two |= t << (8u * (q % 4u) + 2u * (2u * be + e - 30u));
            }
        }
    }
    for (uint i = 0u; i < 12u; i++) {
        uint v = 0u;
        // rounded up, so that multiplying reads the digits back
        for (uint b = 0u; b < 4u; b++) { v |= ((five[4u * i + b] * 256u + 242u) / 243u) << (8u * b); }
        w.v[to + ((i / 4u) * 32u + l) * 4u + i % 4u] = v;
    }
    w.v[to + 384u + l] = two;
}
