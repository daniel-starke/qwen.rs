#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
#include "tile8.glsl"
// The attention of single rows of a call (`slots.glsl`) over the tokens of their texts up to them: the queries `q`
// [n][8][128] f16 over the keys and values `kv` of the row's slot, to `o` [n][1024] int8 in tiles, a scale
// `os` a head. Two heads of the queries share one of the keys.
// A workgroup takes one head. Its four subgroups share the keys, whose rows they load whole: the scores go through
// shared memory, and then each sums the values of its keys. Nothing here depends on the other rows.
// Grid: x = 8, y = rows.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { H4 q; U4 info; H4 kv; U1 o; F1 os; uint layer; };
// rows of keys or values that a subgroup has under way at once
const uint AHEAD = 8u;
shared float score[LONG];
shared vec4 part[4u * 32u];

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x, me = gl_SubgroupID, d = gl_SubgroupInvocationID, l = LANE;
    uvec4 at = info.v[t];
    uint to = TILED8(t, h * 32u + d, 256u);
    if (at.z == 0u) {
        if (me == 0u) { o.v[to] = 0u; }
        if (l == 0u) { os.v[h * CALL + t] = 0.0; }
        return;
    }
    uint n = at.y + 1u, keys = (OWN(at.x, layer) + h / 2u) * LONG * 32u, values = keys + 4u * LONG * 32u;
    vec4 a = vec4(q.v[(t * 8u + h) * 32u + d]);
    [[dont_unroll]] for (uint i = me; i < n; i += 4u * AHEAD) {
        vec4 k[AHEAD];
        [[unroll]] for (uint j = 0u; j < AHEAD; j++) { k[j] = vec4(kv.v[keys + min(i + 4u * j, n - 1u) * 32u + d]); }
        [[unroll]] for (uint j = 0u; j < AHEAD; j++) {
            float s = subgroupAdd(dot(a, k[j]));
            if (d == 0u && i + 4u * j < n) { score[i + 4u * j] = s; }
        }
    }
    barrier();
    float top = -1e30;
    for (uint i = l; i < n; i += 128u) { top = max(top, score[i]); }
    top = subgroupMax(top);
    if (d == 0u) { part[me].x = top; }
    barrier();
    top = max(max(part[0].x, part[1].x), max(part[2].x, part[3].x));
    barrier();
    float sum = 0.0;
    for (uint i = l; i < n; i += 128u) {
        float p = exp(score[i] - top);
        score[i] = p;
        sum += p;
    }
    sum = subgroupAdd(sum);
    if (d == 0u) { part[me].x = sum; }
    barrier();
    sum = part[0].x + part[1].x + part[2].x + part[3].x;
    barrier();
    vec4 s = vec4(0.0);
    [[dont_unroll]] for (uint i = me; i < n; i += 4u * AHEAD) {
        vec4 v[AHEAD];
        [[unroll]] for (uint j = 0u; j < AHEAD; j++) { v[j] = vec4(kv.v[values + min(i + 4u * j, n - 1u) * 32u + d]); }
        [[unroll]] for (uint j = 0u; j < AHEAD; j++) {
            uint r = i + 4u * j;
            if (r < n) { s += score[r] * v[j]; }
        }
    }
    part[l] = s;
    barrier();
    if (me == 0u) {
        s = part[d] + part[32u + d] + part[64u + d] + part[96u + d];
        float most = largest(s);
        o.v[to] = four(s * (127.0 / most));
        if (d == 0u) { os.v[h * CALL + t] = most / (sum * 127.0); }
    }
}
