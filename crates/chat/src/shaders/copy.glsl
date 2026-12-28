#version 450
#include "common.glsl"
// `n` 16-byte words from `from` to `to`: logits from VRAM to host memory, whose
// writes over the bus are fast only in whole lines. Grid: x = n / 256, rounded up.
// With -DCAP a logit x becomes CAP tanh(x OUT / CAP).
layout(local_size_x = 256) in;
#ifdef CAP
layout(push_constant) uniform Pc { V4 from; V4 to; uint n; };
#else
layout(push_constant) uniform Pc { U4 from; U4 to; uint n; };
#endif

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) {
#ifdef CAP
        // (tanh of large values may be computed as inf / inf)
        vec4 e = exp(2.0 * abs(from.v[i]) * (OUT / CAP));
        to.v[i] = sign(from.v[i]) * CAP * (1.0 - 2.0 / (e + 1.0));
#else
        to.v[i] = from.v[i];
#endif
    }
}
