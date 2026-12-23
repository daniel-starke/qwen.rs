#version 450
#include "common.glsl"
#include "q3_code.glsl"
// A Q3_K matrix [rows][256 nb] of a GGUF to the order of `q3_code.glsl`.
// Grid: x = nb, y = rows / 32.
layout(local_size_x = 32) in;
layout(push_constant) uniform Pc { Bytes raw; U1 w; uint nb; };
const uint BLOCK = 110u;

void main() {
    uint l = gl_LocalInvocationID.x, part0 = (l % 4u) * 4u;
    uint to = (gl_WorkGroupID.y * nb + gl_WorkGroupID.x) * TURN * 4u;
    for (uint q = 0u; q < 4u; q++) {
        uint r = gl_WorkGroupID.y * 32u + 8u * q + l / 4u, at = (r * nb + gl_WorkGroupID.x) * BLOCK;
        uint sc = 0u, hi[2] = uint[](0u, 0u);
        for (uint s = 0u; s < 4u; s++) {
            uint lo = 0u;
            for (uint i = 0u; i < 16u; i++) {
                uint e = (part0 + s) * 16u + i, by = i % 4u, j = i / 4u;
                uint v = uint(raw.v[at + 32u + (e / 128u) * 32u + e % 32u]) >> (2u * ((e % 128u) / 32u)) & 3u;
                lo |= v << (8u * by + 2u * j);
                hi[s / 2u] |= (uint(raw.v[at + e % 32u]) >> (e / 32u) & 1u) << (8u * by + 4u * (s % 2u) + j);
            }
            w.v[to + (q * 32u + l) * 4u + s] = lo;
            uint p = part0 + s, g = p / 4u, j = p % 4u;
            uint low = uint(raw.v[at + 96u + 4u * (g & 1u) + j]) >> (g >= 2u ? 4u : 0u) & 15u;
            uint six = low | (uint(raw.v[at + 104u + j]) >> (2u * g) & 3u) << 4u;
            sc |= ((six - 32u) & 63u) << (6u * s);
        }
        w.v[to + ((4u + q / 2u) * 32u + l) * 4u + 2u * (q % 2u)] = hi[0];
        w.v[to + ((4u + q / 2u) * 32u + l) * 4u + 2u * (q % 2u) + 1u] = hi[1];
        w.v[to + (6u * 32u + l) * 4u + q] = sc;
        // (two rows a word)
        if (l % 8u == 0u) {
            uint n = at + nb * BLOCK;
            w.v[to + 7u * 128u + q * 4u + l / 8u] = uint(raw.v[at + 108u]) | uint(raw.v[at + 109u]) << 8u
                | uint(raw.v[n + 108u]) << 16u | uint(raw.v[n + 109u]) << 24u;
        }
    }
}
