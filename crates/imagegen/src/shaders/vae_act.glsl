#version 450
#include "../../../chat/src/shaders/common.glsl"
// The input of a VAE convolution (`vae_mm.glsl`): maps `x` [tiles][ih][iw][ci] f32 to
// `o` [tiles][ih + 2][iw + 2][ci] f16 with a border of zeros, or with flags & 16 of the pixels
// mirrored at the edge ones. flags & 3: 1 = x * inv[pixel] * g[c] (the RMS norm of
// `vae_norm.glsl`), 2 = the same then SiLU, 3 = x * g[c] + inv[c] then SiLU (a group norm's
// scale and shift, `gn.glsl`, [tiles][ci]). `ci` is a multiple of 4.
// Grid: x = (iw + 2) ci / 1024, y = ih + 2, z = tiles.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 x; H4 o; F1 inv; V4 g; uint ci; uint ih; uint iw; uint flags; };

// pixel `i` of `n`, one past either end mirrored
uint mirror(uint i, uint n) { return i == ~0u ? 1u : i == n ? n - 2u : i; }

void main() {
    uint c4 = ci / 4u, i = gl_WorkGroupID.x * 256u + LANE, w = (iw + 2u) * c4, t = gl_WorkGroupID.z;
    if (i >= w) { return; }
    // (the border's 0 - 1 is large)
    uint py = gl_WorkGroupID.y - 1u, px = i / c4 - 1u, c = i % c4;
    if ((flags & 16u) != 0u) {
        py = mirror(py, ih);
        px = mirror(px, iw);
    }
    vec4 v = vec4(0.0);
    if (py < ih && px < iw) {
        uint p = py * iw + px, mode = flags & 3u;
        v = x.v[(t * ih * iw + p) * c4 + c];
        if (mode == 3u) {
            v = v * g.v[t * c4 + c] + V4(uvec2(inv)).v[t * c4 + c];
        } else if (mode != 0u) {
            v *= inv.v[p] * g.v[c];
        }
        if (mode >= 2u) { v = v / (1.0 + exp(-v)); }
    }
    o.v[(t * (ih + 2u) + gl_WorkGroupID.y) * w + i] = f16vec4(v);
}
