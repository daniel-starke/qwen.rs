#version 450
#include "common.glsl"
#include "dims.glsl"
#include "expert.glsl"
// Who takes which expert in a piece, from its `n` positions' routes `pick`
// [n][8]. An expert's positions get rows side by side, padded to `pad` (16 or 32):
//   src   per row its position, or ~0 for padding
//   row   [n][8], the row of each choice
//   tiles (expert, first row) of 128, 64, 32 and 16 rows, in four lists: the second
//         starts at `t64`, the others [NE] further on each
//   fetch the experts chosen whose `from` is not 0, unless `from` is null
//   last  per expert its last position plus 1, 0: not chosen
//   args  the grids of the dispatches that follow (uvec4 each): rows, gate and
//         up of the four tiles, down of them, fetches
// One workgroup does it all, so the counts can stay in shared memory.
layout(local_size_x = 1024) in;
layout(push_constant) uniform Pc {
    Picks pick; U1 src; U1 row; V2U tiles; U1 fetch; Table from; U1 last; U4 args;
    uint n; uint t64; uvec3 gx; uint pad;
};
shared uint cnt[NE], end[NE], cur[NE];

void main() {
    uint i = gl_LocalInvocationID.x;
    if (i < NE) { cnt[i] = 0u; end[i] = 0u; }
    barrier();
    for (uint t = i; t < n; t += 1024u) {
        [[unroll]] for (uint k = 0u; k < TOPK; k++) {
            uint e = pick.v[t * TOPK + k].id;
            atomicAdd(cnt[e], 1u);
            atomicMax(end[e], t + 1u);
        }
    }
    barrier();
    if (i < NE) {
        // rows and tiles before this expert, and in all
        uint a0 = 0u, s0 = 0u;
        uvec4 a = uvec4(0u), s = uvec4(0u);
        for (uint e = 0u; e < NE; e++) {
            if (e == i) { a0 = s0; a = s; }
            uint r = (cnt[e] + pad - 1u) & ~(pad - 1u);
            s0 += r;
            s += uvec4(r >> 7u, (r >> 6u) & 1u, (r >> 5u) & 1u, (r >> 4u) & 1u);
        }
        uint c = cnt[i], r = (c + pad - 1u) & ~(pad - 1u);
        cur[i] = a0;
        last.v[i] = end[i];
        for (uint j = c; j < r; j++) { src.v[a0 + j] = ~0u; }
        for (uint j = 0u; j < r >> 7u; j++) { tiles.v[a.x + j] = uvec2(i, a0 + 128u * j); }
        if ((r & 64u) != 0u) { tiles.v[t64 + a.y] = uvec2(i, a0 + (r & ~127u)); }
        if ((r & 32u) != 0u) { tiles.v[t64 + NE + a.z] = uvec2(i, a0 + (r & ~63u)); }
        if ((r & 16u) != 0u) { tiles.v[t64 + 2u * NE + a.w] = uvec2(i, a0 + (r & ~31u)); }
        if (i == 0u) {
            args.v[0] = uvec4(1u, s0, 1u, 0u);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                args.v[1u + j] = uvec4(gx.x, s[j], 1u, 0u);
                args.v[5u + j] = uvec4(gx.y, s[j], 1u, 0u);
            }
        }
    }
    barrier();
    for (uint t = i; t < n; t += 1024u) {
        [[unroll]] for (uint k = 0u; k < TOPK; k++) {
            uint r = atomicAdd(cur[pick.v[t * TOPK + k].id], 1u);
            src.v[r] = t;
            row.v[t * TOPK + k] = r;
        }
    }
    // (`cur` is done with: the number of fetches)
    barrier();
    if (i == 0u) { cur[0] = 0u; }
    barrier();
    if (any(notEqual(uvec2(from), uvec2(0u)))) {
        if (i < NE && cnt[i] != 0u && any(notEqual(from.at[i], uvec2(0u)))) {
            fetch.v[atomicAdd(cur[0], 1u)] = i;
        }
        barrier();
        if (i == 0u) { args.v[9] = uvec4(gx.z, cur[0], 1u, 0u); }
    }
}
