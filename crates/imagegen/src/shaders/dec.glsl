#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "../../../chat/src/shaders/trellis.glsl"
// A matrix in the trellis code (`mul.glsl`'s TC, with TWO both codes) to f16 weights
// `o` [rows][K], its scales `rs` multiplied in.
// Grid: x = K / 2048 (rounded up), y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 4096;
layout(push_constant) uniform Pc { U1 w; F1 rs; H4 o; U1 w2; F1 r2; };

// the levels of word `j` of a row's `at`, its low and its high halves
void levels(U1 c, uint at, uint j, out ivec4 lo, out ivec4 hi) {
    uint v = c.v[at + j], n = j + 8u < K / 8u ? c.v[at + j + 8u] : v;
    uint m = ((v >> 4u) & 0x0F0F0F0Fu) | ((n << 4u) & 0xF0F0F0F0u);
    uint a = four(v, m), b = four(m, n);
    lo = ivec4(unpack8(int(a)));
    hi = ivec4(unpack8(int(b)));
}

void main() {
    uint r = gl_WorkGroupID.y, j = gl_WorkGroupID.x * 256u + LANE, at = r * (K / 8u);
    if (j >= K / 8u) { return; }
    ivec4 lo, hi;
    levels(w, at, j, lo, hi);
    vec4 a = vec4(lo), b = vec4(hi);
#ifdef TWO
    levels(w2, at, j, lo, hi);
    float q = r2.v[r];
    a += q * vec4(lo);
    b += q * vec4(hi);
#endif
    float s = rs.v[r];
    // 4 words are 32 elements, the low halves' 16 first
    uint to = r * (K / 4u) + (j / 4u) * 8u + (j & 3u);
    o.v[to] = f16vec4(a * s);
    o.v[to + 4u] = f16vec4(b * s);
}
