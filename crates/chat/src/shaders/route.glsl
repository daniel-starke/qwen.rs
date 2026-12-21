#version 450
#include "common.glsl"
#include "dims.glsl"
#ifdef KEEP
#include "expert.glsl"
#endif
// Every position's 8 best of 256 experts by the logits `lg`, with their
// softmax weights renormalized over the 8. Their numbers also go to `seen`,
// host memory, unless that is null. Grid: y = positions.
// -DKEEP, for a few positions: the choices resolved go to `res`. An expert that is in host
// memory gets one of the empty slots of `land`, if there is one left, and the products
// store what they read there. Its number, with `base` added, goes to `landed`. `claim` is 1 for
// those in host memory, so that of several positions one gets the slot.
layout(local_size_x_id = 21) in;
#ifdef KEEP
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer Chosen { Pick v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Land { uint taken; uint many; uvec2 at[]; };
layout(push_constant) uniform Pc { F1 lg; Chosen o; uvec2 seen; Table tab; U1 claim; Land land; U1 landed; Ress res; uint base; };
#else
struct Pick { uint id; float w; };
layout(buffer_reference, std430, buffer_reference_align = 8) writeonly buffer Chosen { Pick v[]; };
layout(push_constant) uniform Pc { F1 lg; Chosen o; uvec2 seen; };
#endif
shared float v[NE];
shared float top[TOPK];

void main() {
    uint t = gl_WorkGroupID.y, i = gl_LocalInvocationID.x;
    float a = lg.v[t * NE + i];
    // Every place of the choice must get an expert: the lists of a piece count them, and a number that
    // is none makes grids that never end. NaN compares as nothing, so it is the last choice.
    if ((floatBitsToUint(a) & 0x7FFFFFFFu) > 0x7F800000u) { a = -1e30; }
    v[i] = a;
    barrier();
    uint rank = 0u;
    for (uint j = 0u; j < NE; j++) { rank += uint(v[j] > a || (v[j] == a && j < i)); }
    if (rank < TOPK) { top[rank] = a; }
    barrier();
    if (rank < TOPK) {
        float s = 0.0;
        for (uint j = 0u; j < TOPK; j++) { s += exp(top[j] - a); }
        o.v[t * TOPK + rank] = Pick(i, 1.0 / s);
        if (any(notEqual(seen, uvec2(0u)))) { U1(seen).v[t * TOPK + rank] = i; }
#ifdef KEEP
        uvec2 keep = uvec2(0u);
        if (claim.v[i] == 1u && atomicCompSwap(claim.v[i], 1u, 2u) == 1u) {
            uint k = atomicAdd(land.taken, 1u);
            if (k < land.many) {
                keep = land.at[k];
                landed.v[k] = base + i;
            }
        }
        res.v[t * TOPK + rank] = Res(tab.at[i], keep, i, 1.0 / s);
#endif
    }
}
