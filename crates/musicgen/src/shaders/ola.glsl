#version 450
#include "../../../chat/src/shaders/common.glsl"
// Sound from windowed frames `f` [frames][N] vec2 that lie HOP samples apart, the first one's middle
// at sample 0: sample s of `o` is the sum of all that reach it over the sum of their windows' squares.
// Grid: samples / 256.
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer O2 { vec2 v[]; };
layout(push_constant) uniform Pc { O2 f; O2 o; uint frames; uint n; };
#ifndef N
#define N 4096u
#define HOP 480u
#endif

void main() {
    uint s = gl_WorkGroupID.x * 256u + LANE;
    if (s >= n) { return; }
    uint at = s + N / 2u, last = min(at / HOP, frames - 1u);
    uint first = at < N ? 0u : (at - N) / HOP + 1u;
    vec2 v = vec2(0.0);
    float e = 0.0;
    for (uint t = first; t <= last; t++) {
        uint i = at - t * HOP;
        float w = sin(3.141592653589793 * float(i) / float(N));
        w *= w;
        v += f.v[t * N + i];
        e += w * w;
    }
    o.v[s] = v / e;
}
