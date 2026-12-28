#version 450
#include "common.glsl"
// `pl_glu.glsl`'s rows as int8 with a scale per row, of every 32 elements the even ones first.
// With -DSUMS in their order, and the sums of each 256 of them, [K / 256][XS] by position, to `xs`.
// Grid: x = K / (4 VEC), y = positions.
#ifndef VEC
#define VEC 256
#endif
layout(local_size_x = VEC) in;
layout(constant_id = 0) const uint K = 17408;
// the transform's blocks
layout(constant_id = 2) const uint B = 1024;
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer U2 { uint16_t v[]; };
#ifdef SUMS
layout(constant_id = 1) const uint XS = 1152;
layout(push_constant) uniform Pc { H4 x; F1 mx; U1 q; F1 ts; U1 xs; };
shared int sums[8];
#else
layout(push_constant) uniform Pc { H4 x; F1 mx; U2 q; F1 ts; };
#endif

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    float m = 1e-20;
    [[unroll]] for (uint j = 0u; j < K / B; j++) { m = max(m, mx.v[t * (K / B) + j]); }
    if (gl_WorkGroupID.x == 0u && i == 0u) { ts.v[t] = m / 127.0; }
    uint at = (t * K + gl_WorkGroupID.x * (VEC * 4u)) / 4u + i;
    i8vec4 b = i8vec4(clamp(roundEven(vec4(x.v[at]) * (127.0 / m)), -127.0, 127.0));
#ifdef SUMS
    q.v[at] = pack32(b);
    uint g = gl_SubgroupID;
    sums[g] = subgroupAdd(int(b.x) + int(b.y) + int(b.z) + int(b.w));
    barrier();
    if (g % 2u == 0u && gl_SubgroupInvocationID == 0u) {
        xs.v[(gl_WorkGroupID.x * 4u + g / 2u) * XS + t] = uint(sums[g] + sums[g + 1u]);
    }
#else
    uint to = (at & ~7u) * 2u + (at & 7u);
    q.v[to] = pack16(u8vec2(b.xz));
    q.v[to + 8u] = pack16(u8vec2(b.yw));
#endif
}
