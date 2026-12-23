#version 450
#include "../../../chat/src/shaders/common.glsl"
// The frames `o` [frames][N] vec2 of the spectra `s` (`nf_spec`), times the Hann window; the bin N / 2 is
// zero. Grid: 1, frames.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 s; V2 o; uint frames; };
#include "fft.glsl"

void main() {
    uint t = gl_WorkGroupID.y, lane = LANE;
    if (t >= frames) { return; }
    [[unroll]] for (uint e = 0u; e < N / 256u; e++) {
        uint i = lane + e * 256u, k = turned(i);
        vec4 b = k == N / 2u ? vec4(0.0) : s.v[t * (N / 2u) + min(k, N - k)];
        z[i] = k < N / 2u ? both(b) : mirrored(b);
    }
    turn(lane);
    [[unroll]] for (uint e = 0u; e < N / 256u; e++) {
        uint i = lane + e * 256u;
        o.v[t * N + i] = z[i] * (hann(i) / float(N));
    }
}
