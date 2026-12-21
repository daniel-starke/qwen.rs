#version 450
#include "../../../chat/src/shaders/common.glsl"
// The VAE's RMS norm scale per pixel (`F.normalize` times sqrt(c)): `inv`[p] =
// sqrt(c) / max(|x[p]|, 1e-12) of `x` [n][c] f32; `vae_conv.glsl` applies it
// with the weights. A subgroup a pixel.
// Grid: x = pixels / 8.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { F1 x; F1 inv; uint n; uint c; };

void main() {
    uint p = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (p >= n) { return; }
    float s = 0.0;
    for (uint i = gl_SubgroupInvocationID; i < c; i += 32u) { float v = x.v[p * c + i]; s += v * v; }
    s = subgroupAdd(s);
    if (gl_SubgroupInvocationID == 0u) { inv.v[p] = sqrt(float(c)) / max(sqrt(s), 1e-12); }
}
