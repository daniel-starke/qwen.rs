#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/trellis.glsl"
// A matrix in the trellis code (`mul.glsl`'s, with TWO both codes) to int8 weights `o` [rows][K]
// and their scales `so` [rows]: the range that a row's levels can have at 127.
// Grid: x = K / 2048 (rounded up), y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 4096;
layout(push_constant) uniform Pc { U1 w; F1 rs; U1 o; U1 w2; F1 r2; F1 so; };

// the levels of word `j` of a row's `at`, its low and its high halves
void levels(U1 c, uint at, uint j, out ivec4 lo, out ivec4 hi) {
    uint v = c.v[at + j], n = j + 8u < K / 8u ? c.v[at + j + 8u] : v;
    uint m = ((v >> 4u) & 0x0F0F0F0Fu) | ((n << 4u) & 0xF0F0F0F0u);
    lo = ivec4(unpack8(int(four(v, m))));
    hi = ivec4(unpack8(int(four(m, n))));
}

void main() {
    uint r = gl_WorkGroupID.y, j = gl_WorkGroupID.x * 256u + LANE, at = r * (K / 8u);
    if (j >= K / 8u) { return; }
    ivec4 lo, hi;
    levels(w, at, j, lo, hi);
    vec4 a = vec4(lo), b = vec4(hi);
    float top = 128.0;
#ifdef TWO
    levels(w2, at, j, lo, hi);
    float q = r2.v[r];
    a += q * vec4(lo);
    b += q * vec4(hi);
    top += 128.0 * abs(q);
#endif
    float f = 127.0 / top;
    if (j == 0u) { so.v[r] = rs.v[r] / f; }
    // 4 words are 32 elements, the low halves' 16 first
    uint to = r * (K / 4u) + (j / 4u) * 8u + (j & 3u);
    o.v[to] = pack32(i8vec4(round(a * f)));
    o.v[to + 4u] = pack32(i8vec4(round(b * f)));
}
