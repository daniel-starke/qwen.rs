#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "place.glsl"
#extension GL_KHR_shader_subgroup_ballot : require
// After the attention of a few queries: which of the blocks they read from
// host memory get which slots of the cache, as `list` [m] of block and slot and
// the grid `args` of the copies (`kv_copy.glsl`). `tab` (`place.glsl`) names the
// slots at once: it is read again only after the copies.
// The slots are a clock: its hand passes those used since it was there last,
// and takes the others. One round at most, so no block of this call loses its
// slot. `own` [slots]: a slot's block plus 1; `used` [slots]; `hand` [1].
// Grid: 1.
layout(local_size_x = 512) in;
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer C1 { uint v[]; };
layout(push_constant) uniform Pc {
    U1 sel; U1 pos; C1 tab; U1 own; C1 used; U1 hand; V2U list; U1 args; uint win; uint slots; uint n;
};
#define TAKEN ~0u
shared uint want[512];
shared uint m, got, stop;
shared uint part[16];

void main() {
    uint i = gl_LocalInvocationID.x, l = LANE, sg = gl_SubgroupID;
    uint last = (pos.v[0] + n - 1u) / 4u;
    if (i == 0u) { m = 0u; got = 0u; stop = 0u; }
    barrier();
    for (uint y = 0u; y < n; y++) {
        uint nb = (pos.v[0] + y + 1u) / 4u;
        if (i >= nb) { continue; }
        uint b = nb > 512u ? sel.v[y * 512u + i] : i;
        if (in_ring(b, last, win)) { continue; }
        uint s = tab.v[b];
        if (s != 0u && s != TAKEN) {
            used.v[s - 1u] = 1u;
        } else if (atomicCompSwap(tab.v[b], 0u, TAKEN) == 0u) {
            uint at = atomicAdd(m, 1u);
            if (at < 512u) { want[at] = b; } else { tab.v[b] = 0u; }
        }
    }
    memoryBarrierBuffer();
    barrier();
    uint all = min(m, 512u), h = hand.v[0];
    // (the copies of `got` as each sees it stay the same over a turn)
    for (uint c = 0u; c < slots; c += 512u) {
        barrier();
        uint before = got;
        barrier();
        if (before >= all) { break; }
        uint s = (h + c + l) % slots;
        bool free = used.v[s] == 0u;
        uint f = free ? 1u : 0u, sum = subgroupAdd(f);
        if (subgroupElect()) { part[sg] = sum; }
        barrier();
        uint rank = before + subgroupExclusiveAdd(f);
        [[unroll]] for (uint j = 0u; j < 16u; j++) { if (j < sg) { rank += part[j]; } }
        if (rank < all) {
            used.v[s] = 0u;
            atomicMax(stop, c + l + 1u);
            if (free) {
                uint old = own.v[s], b = want[rank];
                if (old != 0u) { tab.v[old - 1u] = 0u; }
                own.v[s] = b + 1u;
                tab.v[b] = s + 1u;
                list.v[rank] = uvec2(b, s);
                atomicAdd(got, 1u);
            }
        }
    }
    barrier();
    // no room: they stay in host memory
    if (i >= got && i < all) { tab.v[want[i]] = 0u; }
    if (i == 0u) {
        hand.v[0] = (h + stop) % slots;
        args.v[0] = got;
        args.v[1] = 1u;
        args.v[2] = 1u;
    }
}
