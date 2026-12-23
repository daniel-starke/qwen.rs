#version 450
#include "../../../chat/src/shaders/common.glsl"
// The spectra of frames of N samples, HOP apart, the first one's middle at sample 0, under a Hann window:
// `o` [frames][N / 2] vec4, a bin of the left and of the right channel. Their sound is `s` [n] vec2 less
// `sub` if there is one, nothing beyond its ends; without `s` normal noise, a function of the sample's
// place in the song alone (`at`: that of sample 0).
// Grid: 1, frames.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V2 s; V2 sub; V4 o; uint frames; uint n; uint at; };
#include "fft.glsl"

vec2 normal(uint i) {
    uvec2 v = uvec2(i, 0x9e3779b9u) * 1664525u + 1013904223u;
    [[unroll]] for (uint r = 0u; r < 2u; r++) {
        v.x += v.y * 1664525u;
        v.y += v.x * 1664525u;
        v ^= v >> 16u;
    }
    vec2 u = (vec2(v) + 0.5) / 4294967296.0;
    return sqrt(-2.0 * log(u.x)) * vec2(cos(TAU * u.y), sin(TAU * u.y));
}

vec2 heard(int i) {
    if (uvec2(s) == uvec2(0u)) { return normal(at + uint(i)); }
    if (i < 0 || i >= int(n)) { return vec2(0.0); }
    vec2 v = s.v[i];
    return uvec2(sub) == uvec2(0u) ? v : v - sub.v[i];
}

void main() {
    uint t = gl_WorkGroupID.y, lane = LANE;
    if (t >= frames) { return; }
    [[unroll]] for (uint e = 0u; e < N / 256u; e++) {
        uint i = lane + e * 256u, k = turned(i);
        z[i] = heard(int(t * HOP + k) - int(N / 2u)) * vec2(hann(k), -hann(k));
    }
    turn(lane);
    [[unroll]] for (uint e = 0u; e < N / 512u; e++) {
        uint k = lane + e * 256u;
        vec2 a = z[k] * vec2(1.0, -1.0), b = z[(N - k) % N];
        // (b: the conjugate of the mirrored bin)
        vec2 l = a + b, r = a - b;
        o.v[t * (N / 2u) + k] = 0.5 * vec4(l, r.y, -r.x);
    }
}
