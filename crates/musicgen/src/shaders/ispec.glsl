#version 450
#include "../../../chat/src/shaders/common.glsl"
// The inverse transform of a frame of both channels: `l`, `r` [n][2048] f16, a bin's real and imaginary
// part (the bin 2048 is zero), to `o` [n][4096] vec2, the
// samples of the left and the right channel, times the Hann window. Both spectra are those of real
// signals, so l + i r is one complex transform.
// Grid: n.
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer O2 { vec2 v[]; };
layout(push_constant) uniform Pc { H2 l; H2 r; O2 o; uint n; };
#define N 4096u
#define BITS 12u
#include "fft.glsl"

vec2 bin(H2 s, uint t, uint k) {
    // (what a real signal has at its bin 0)
    vec2 v = vec2(s.v[t * 2048u + k]);
    return k == 0u ? vec2(v.x, 0.0) : v;
}

void main() {
    uint t = gl_WorkGroupID.x, lane = LANE;
    if (t >= n) { return; }
    [[unroll]] for (uint e = 0u; e < N / 256u; e++) {
        uint i = lane + e * 256u, k = turned(i), m = N - k;
        vec2 v = vec2(0.0);
        if (k < N / 2u) {
            vec2 a = bin(l, t, k), b = bin(r, t, k);
            v = vec2(a.x - b.y, a.y + b.x);
        } else if (k > N / 2u) {
            vec2 a = bin(l, t, m), b = bin(r, t, m);
            v = vec2(a.x + b.y, b.x - a.y);
        }
        z[i] = v;
    }
    turn(lane);
    [[unroll]] for (uint e = 0u; e < N / 256u; e++) {
        uint i = lane + e * 256u;
        o.v[t * N + i] = z[i] * (hann(i) / float(N));
    }
}
