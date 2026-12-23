#version 450
#include "../../../chat/src/shaders/common.glsl"
// A gated residual: x[t] += g * y[t] * S, `x`, `y` [n][D] f32 (`y` f16 with HY), `g` [D].
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint D = 4096;
layout(constant_id = 1) const float S = 1.0;
#ifdef HY
#define Y H4
#else
#define Y V4
#endif
layout(push_constant) uniform Pc { V4 x; Y y; V4 g; };

void main() {
    uint at = gl_WorkGroupID.y * (D / 4u);
    for (uint c = LANE; c < D / 4u; c += 256u) { x.v[at + c] += g.v[c] * (S == 1.0 ? vec4(y.v[at + c]) : vec4(y.v[at + c]) * S); }
}
