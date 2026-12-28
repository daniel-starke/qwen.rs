#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "kv.glsl"
// Whole blocks of keys and values (`kv.glsl`) between host memory `kr`, `vr` and
// VRAM `k`, `v`, which has a ring of `win` blocks and behind it the cache.
//   Block `list` [x].x from host memory to slot `list` [x].y of the cache. Grid: x = copies.
//   With -DSTORE the blocks that the `n` positions from `pos` on touch, from the ring to host memory: the
//   heads' kernel would write the values there byte by byte over the bus. Grid: x = such blocks at most.
layout(local_size_x = 128) in;
#ifdef STORE
layout(push_constant) uniform Pc { U4 kr; U4 vr; U4 k; U4 v; U1 pos; uint win; uint n; };
#else
layout(push_constant) uniform Pc { V2U list; U4 kr; U4 vr; U4 k; U4 v; uint win; };
#endif

void main() {
    uint i = gl_LocalInvocationID.x;
    U4 s = U4(scales_at(uint64_t(k), uint64_t(v))), sr = U4(scales_at(uint64_t(kr), uint64_t(vr)));
#ifdef STORE
    uint b = pos.v[0] / 4u + gl_WorkGroupID.x, from = b % win;
    if (b > (pos.v[0] + n - 1u) / 4u) { return; }
    kr.v[b * 128u + i] = k.v[from * 128u + i];
    vr.v[b * 128u + i] = v.v[from * 128u + i];
    if (i < 4u) { sr.v[b * 4u + i] = s.v[from * 4u + i]; }
#else
    uvec2 c = list.v[gl_WorkGroupID.x];
    uint to = win + c.y;
    k.v[to * 128u + i] = kr.v[c.x * 128u + i];
    v.v[to * 128u + i] = vr.v[c.x * 128u + i];
    if (i < 4u) { s.v[to * 4u + i] = sr.v[c.x * 4u + i]; }
#endif
}
