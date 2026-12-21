#version 450
#include "common.glsl"
// The 512 blocks with the highest scores of one query of a call,
// ascending: two counting passes over the f16 scores' bits (not negative, so
// they order as integers) find the 512th best score exactly, a third pass
// collects the blocks. Of equal scores at the limit the first blocks win, so the
// list, whose order the attention's sums follow, is the same every time. A query with
// no more than 512 blocks gets no list: it attends to all of them.
//   s [Q][nb] f16 (nb a multiple of 8), sel [Q][512]
// Grid: x = queries; query x is at position p = pos + q0 + x and sees the
// blocks [0, (p + 1) / 4).
#define TOP 512u
layout(local_size_x = 1024) in;
layout(push_constant) uniform Pc { U4 s; U1 sel; U1 pos; uint nb; uint q0; };

shared uint hist[1024];
shared uint part[33];
shared uint cut;    // bin of the 512th score
shared uint above;  // scores in higher bins
shared uvec2 parts[32];

// Finds the bin that holds the 512th value; `base` values are above all bins.
void find(uint bins, uint base) {
    uint i = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    // bins in descending order along the invocations
    uint b = bins - 1u - i;
    uint c = i < bins ? hist[b] : 0u;
    uint in_sg = subgroupAdd(c);
    if (subgroupElect()) { part[sg] = in_sg; }
    barrier();
    uint up = base;
    for (uint k = 0u; k < sg; k++) { up += part[k]; }
    up += subgroupExclusiveAdd(c);
    if (i < bins && up < TOP && up + c >= TOP) { cut = b; above = up; }
    barrier();
}

void main() {
    uint y = gl_WorkGroupID.x, i = gl_LocalInvocationID.x;
    uint n = min((pos.v[0] + q0 + y + 1u) / 4u, nb);
    if (n <= TOP) { return; }
    uint at = y * (nb / 8u), ng = (n + 7u) / 8u;
    hist[i] = 0u;
    if (i == 0u) { cut = 0u; above = 0u; }
    barrier();
    for (uint g = i; g < ng; g += 1024u) {
        uvec4 v = s.v[at + g];
        for (uint k = 0u; k < 8u; k++) {
            if (g * 8u + k < n) { atomicAdd(hist[(v[k / 2u] >> (16u * (k & 1u) + 5u)) & 1023u], 1u); }
        }
    }
    barrier();
    find(1024u, 0u);
    uint hi = cut, ab = above;
    barrier();
    hist[i] = 0u;
    barrier();
    for (uint g = i; g < ng; g += 1024u) {
        uvec4 v = s.v[at + g];
        for (uint k = 0u; k < 8u; k++) {
            uint a = (v[k / 2u] >> (16u * (k & 1u))) & 0x7FFFu;
            if (g * 8u + k < n && (a >> 5u) == hi) { atomicAdd(hist[a & 31u], 1u); }
        }
    }
    barrier();
    find(32u, ab);
    uint lim = hi << 5u | cut, room = TOP - above, sg = gl_SubgroupID;
    // scores above the limit and at it, in the blocks before
    uvec2 all = uvec2(0u);
    for (uint g0 = 0u; g0 < ng; g0 += 1024u) {
        uint g = g0 + LANE;
        uvec4 v = g < ng ? s.v[at + g] : uvec4(0u);
        uvec2 own = uvec2(0u);
        uint kind[8];
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            uint a = (v[k / 2u] >> (16u * (k & 1u))) & 0x7FFFu;
            kind[k] = g * 8u + k >= n || a < lim ? 2u : a == lim ? 1u : 0u;
            if (kind[k] < 2u) { own[kind[k]]++; }
        }
        uvec2 sum = subgroupAdd(own), up = all + subgroupExclusiveAdd(own);
        if (subgroupElect()) { parts[sg] = sum; }
        barrier();
        [[unroll]] for (uint j = 0u; j < 32u; j++) {
            if (j < sg) { up += parts[j]; }
            all += parts[j];
        }
        [[unroll]] for (uint k = 0u; k < 8u; k++) {
            if (kind[k] == 2u) { continue; }
            if (kind[k] == 0u || up.y < room) { sel.v[y * TOP + up.x + min(up.y, room)] = g * 8u + k; }
            up[kind[k]]++;
        }
        barrier();
    }
}
