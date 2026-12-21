#version 450
#include "../../../chat/src/shaders/common.glsl"
// SwiGLU of the MLP: `y` [n][2][F] f32 (gate, then up) to `h` [n][F]
// f16, h = silu(gate) * up * S (S keeps a large hidden state within f16).
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint F = 12288;
layout(constant_id = 1) const float S = 1.0;
layout(push_constant) uniform Pc { V4 y; H4 h; };

void main() {
    uint t = gl_WorkGroupID.y;
    for (uint c = LANE; c < F / 4u; c += 256u) {
        vec4 g = y.v[t * (F / 2u) + c], u = y.v[t * (F / 2u) + F / 4u + c];
        h.v[t * (F / 4u) + c] = f16vec4(g / (1.0 + exp(-g)) * u * S);
    }
}
