#version 450
#include "../../../chat/src/shaders/common.glsl"
// The VAE's shortcuts between resolutions, added to `x` [h][w][co] from `i`
// [ih][iw][ci]. mode 0, `AvgDown3D` (one frame padded in front to `ft`
// frames with zeros): channel-major groups of ft fs fs values per input
// channel, ci ft fs fs / co of them averaged per output channel. mode 1,
// `DupUp3D` (first chunk): output channel c at (2y + a, 2x + b) is input
// channel (c ft 4 + (ft - 1) 4 + 2a + b) / (co ft 4 / ci).
// Grid: x = h w co / 256.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { F1 x; F1 i; uint n; uint co; uint ci; uint w; uint iw; uint ft; uint fs; uint mode; };

void main() {
    uint e = gl_GlobalInvocationID.x;
    if (e >= n) { return; }
    uint o = e % co, px = e / co, xx = px % w, yy = px / w;
    if (mode == 1u) {
        uint f = ft * 4u, rep = co * f / ci;
        uint a = yy & 1u, b = xx & 1u;
        x.v[e] += i.v[((yy >> 1u) * iw + (xx >> 1u)) * ci + (o * f + (ft - 1u) * 4u + 2u * a + b) / rep];
        return;
    }
    uint f = ft * fs * fs, gsz = ci * f / co;
    float s = 0.0;
    for (uint k = o * gsz; k < (o + 1u) * gsz; k++) {
        uint c = k / f, t = (k / (fs * fs)) % ft, a = (k / fs) % fs, b = k % fs;
        if (t == ft - 1u) { s += i.v[((fs * yy + a) * iw + fs * xx + b) * ci + c]; }
    }
    x.v[e] += s / float(gsz);
}
