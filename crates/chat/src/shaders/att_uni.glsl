#version 450
#include "common.glsl"
// The blocks that T neighbouring queries of a call attend to, for `att_t`:
// their selected blocks (or all, for a query with no more than 512) and the
// incomplete block of each, in ascending order, each once with a bit for every
// query that reads it (bit q: query x * T + q). Keys behind a query's own
// position are not its own: `att_t` checks that per key.
//   sel [Q][512] (`topk`), uni [tiles][UMAX] (block << 8 | bits), cnt [tiles]
// Grid: x = tiles; query y is at position pos + y, there are n.
layout(constant_id = 0) const uint T = 2;
#define WIN 8192u
#define UMAX ((T * 513u + 63u) / 64u * 64u)
layout(local_size_x = 512) in;
layout(push_constant) uniform Pc { U1 sel; U1 uni; U1 cnt; U1 pos; uint n; };

// a byte of bits per block of the window
shared uint mk[WIN / 4u];
shared uint part[16];

void main() {
    uint x = gl_WorkGroupID.x, i = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint y0 = x * T, qn = min(T, n - y0), p0 = pos.v[0] + y0;
    // the last query's incomplete block is the highest
    uint hi = (p0 + qn) / 4u;
    uint total = 0u;
    for (uint lo = 0u; lo <= hi; lo += WIN) {
        for (uint j = i; j < WIN / 4u; j += 512u) { mk[j] = 0u; }
        barrier();
        for (uint j = i; j < qn * 513u; j += 512u) {
            uint q = j / 513u, e = j % 513u, all = (p0 + q + 1u) / 4u, nb = min(all, 512u);
            if (e > nb) { continue; }
            uint b = e == nb ? all : all > 512u ? sel.v[(y0 + q) * 512u + e] : e;
            if (b >= lo && b - lo < WIN) { atomicOr(mk[(b - lo) / 4u], 1u << (8u * ((b - lo) & 3u) + q)); }
        }
        barrier();
        // invocation i compacts the 16 blocks from lo + 16 i
        uint c = 0u;
        [[unroll]] for (uint k = 0u; k < 4u; k++) { uint w = mk[i * 4u + k]; [[unroll]] for (uint s = 0u; s < 32u; s += 8u) { c += (w >> s & 255u) != 0u ? 1u : 0u; } }
        uint in_sg = subgroupAdd(c);
        if (subgroupElect()) { part[sg] = in_sg; }
        barrier();
        uint at = total, all = 0u;
        for (uint k = 0u; k < 16u; k++) { at += k < sg ? part[k] : 0u; all += part[k]; }
        at += subgroupExclusiveAdd(c);
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            uint w = mk[i * 4u + k];
            [[unroll]] for (uint s = 0u; s < 4u; s++) {
                uint bits = w >> (8u * s) & 255u;
                if (bits != 0u) { uni.v[x * UMAX + at] = (lo + i * 16u + k * 4u + s) << 8u | bits; at++; }
            }
        }
        total += all;
        barrier();
    }
    if (i == 0u) { cnt.v[x] = total; }
}
