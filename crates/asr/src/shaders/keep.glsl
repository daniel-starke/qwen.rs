#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
// What a layer of the decoder hears: the keys and values `x` [n][2][8][128] f16 of a piece's rows, to the piece's
// slot in int8 (`slots.glsl`). The keys pass an RMS norm over the head by `w` [128].
// Grid: x = 2, y = rows.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { H4 x; V4 w; U1 sound; uint slot; uint layer; };

void main() {
    uint t = gl_WorkGroupID.y, part = gl_WorkGroupID.x, h = part * 8u + gl_SubgroupID, d = gl_SubgroupInvocationID;
    vec4 a = vec4(x.v[t * 512u + part * 256u + LANE]);
    float unit = 1.0;
    if (part == 0u) {
        unit = inversesqrt(subgroupAdd(dot(a, a)) / 128.0 + EPS);
        a *= w.v[d];
    }
    vec4 b = abs(a);
    float top = max(subgroupMax(max(max(b.x, b.y), max(b.z, b.w))), 1e-30);
    uint first = SOUND(slot, layer) * 4u;
    // (the keys of 32 rows are turned: 16 bytes of each, then the next 16)
    uint at = part == 0u ? (t & ~31u) * 32u + (d >> 2u) * 128u + (t & 31u) * 4u + (d & 3u) : t * 32u + d;
    sound.v[first + h * HEARD * 32u + at] = pack32(i8vec4(round(a * (127.0 / top))));
    if (d == 0u) { F1(uvec2(sound)).v[first + 16u * HEARD * 32u + h * HEARD + t] = top * unit / 127.0; }
}
