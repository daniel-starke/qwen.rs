#version 450
#include "common.glsl"
// `pl_glu.glsl`'s rows as int8 with a scale per row, of every 32 elements the even ones first.
// Grid: x = K / 1024, y = positions.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 17408;
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer U2 { uint16_t v[]; };
layout(push_constant) uniform Pc { H4 x; F1 mx; U2 q; F1 ts; };

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    float m = 1e-20;
    [[unroll]] for (uint j = 0u; j < K / 1024u; j++) { m = max(m, mx.v[t * (K / 1024u) + j]); }
    if (gl_WorkGroupID.x == 0u && i == 0u) { ts.v[t] = m / 127.0; }
    uint at = (t * K + gl_WorkGroupID.x * 1024u) / 4u + i;
    i8vec4 b = i8vec4(clamp(roundEven(vec4(x.v[at]) * (127.0 / m)), -127.0, 127.0));
    uint to = (at & ~7u) * 2u + (at & 7u);
    q.v[to] = pack16(u8vec2(b.xz));
    q.v[to + 8u] = pack16(u8vec2(b.yw));
}
