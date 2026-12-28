#version 450
#include "../../../chat/src/shaders/common.glsl"
#include "slots.glsl"
#include "tile8.glsl"
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_ballot : require
// The attention of single rows of a call (`slots.glsl`) over what is heard: the queries `x` [n][8][128] f16, which pass an
// RMS norm over the head by `w` [128] and become int8, over the keys and values `kv` of the row's slot, to `o` [n][1024]
// int8 in tiles, a scale `os` a head.
// A workgroup is a subgroup and takes one head. A lane has whole keys, one of each 32, which lie turned for that:
// their scores need no sums over lanes and are exact. The values, of which a lane has four channels, are loaded
// only for rows whose weight counts: most of a piece's rows have next to none.
// Grid: x = 8, y = rows.
layout(local_size_x = 32) in;
// the head whose weights go to `seen` [n][HEARD] too, 8: none
layout(constant_id = 0) const uint TOLD = 8u;
layout(push_constant) uniform Pc { H4 x; V4 w; U4 info; U4 kv; U1 o; F1 os; F1 seen; uint layer; };
// a weight that is a smaller part of the largest one is none
const float LEAST = 1e-3;
const uint TILES = HEARD / 32u;
// blocks of 32 keys, and rows of values, that are under way at once: the memory is slow to answer, not to send
#ifndef KEYS
#define KEYS 4u
#endif
#ifndef VALUES
#define VALUES 32u
#endif
// the rows that count and their weights, one behind the last
shared vec2 list[HEARD];
shared uint query[32];

void main() {
    uint t = gl_WorkGroupID.y, h = gl_WorkGroupID.x, l = gl_SubgroupInvocationID;
    uvec4 at = info.v[t];
    uint to = TILED8(t, h * 32u + l, 256u), n = at.z;
    if (n == 0u) {
        o.v[to] = 0u;
        if (l == 0u) { os.v[h * CALL + t] = 0.0; }
        return;
    }
    // where the head's keys and values are, in 16 bytes, and their scales
    uint keys = SOUND(at.x, layer) + h * HEARD * 8u, values = keys + 8u * HEARD * 8u;
    F1 scales = F1(uvec2(kv));
    uint ks = (SOUND(at.x, layer) + 16u * HEARD * 8u) * 4u + h * HEARD + l, vs = ks + 8u * HEARD;
    uvec4 a[8];
    vec4 q = vec4(x.v[(t * 8u + h) * 32u + l]);
    float f = inversesqrt(subgroupAdd(dot(q, q)) / 128.0 + EPS) * 0.0883883476;
    q *= w.v[l];
    float high = largest(q);
    query[l] = four(q * (127.0 / high));
    f *= high / 127.0;
    subgroupBarrier();
    [[unroll]] for (uint c = 0u; c < 8u; c++) { a[c] = uvec4(query[c * 4u], query[c * 4u + 1u], query[c * 4u + 2u], query[c * 4u + 3u]); }
    float p[TILES], top = -1e30;
    [[unroll]] for (uint i = 0u; i < TILES; i++) { p[i] = -1e30; }
    [[unroll]] for (uint i = 0u; i < TILES; i += KEYS) {
        if (i * 32u >= n) { break; }
        uvec4 k[KEYS * 8u];
        float s[KEYS];
        [[unroll]] for (uint j = 0u; j < KEYS && i + j < TILES; j++) {
            [[unroll]] for (uint c = 0u; c < 8u; c++) { k[j * 8u + c] = kv.v[keys + ((i + j) * 8u + c) * 32u + l]; }
            s[j] = scales.v[ks + (i + j) * 32u] * f;
        }
        [[unroll]] for (uint j = 0u; j < KEYS && i + j < TILES; j++) {
            int d = 0;
            [[unroll]] for (uint c = 0u; c < 8u; c++) {
                [[unroll]] for (uint e = 0u; e < 4u; e++) { d += dotPacked4x8EXT(int32_t(a[c][e]), int32_t(k[j * 8u + c][e])); }
            }
            if ((i + j) * 32u + l < n) { p[i + j] = float(d) * s[j]; }
            top = max(top, p[i + j]);
        }
    }
    top = subgroupMax(top);
    float sum = 0.0;
    [[unroll]] for (uint i = 0u; i < TILES; i++) {
        p[i] = exp(p[i] - top);
        sum += p[i];
    }
    sum = subgroupAdd(sum);
    if (h == TOLD) {
        [[unroll]] for (uint i = 0u; i < TILES; i++) { seen.v[t * HEARD + i * 32u + l] = p[i] / sum; }
    }
    uint count = 0u;
    [[unroll]] for (uint i = 0u; i < TILES; i++) {
        uvec4 b = subgroupBallot(p[i] > LEAST);
        if (p[i] > LEAST) { list[count + subgroupBallotExclusiveBitCount(b)] = vec2(uintBitsToFloat(i * 32u + l), p[i] * scales.v[vs + i * 32u]); }
        count += subgroupBallotBitCount(b);
    }
    subgroupBarrier();
    vec4 s = vec4(0.0);
    U1 bytes = U1(uvec2(kv));
    [[dont_unroll]] for (uint i = 0u; i < count; i += VALUES) {
        uint v[VALUES];
        [[unroll]] for (uint j = 0u; j < VALUES; j++) { v[j] = bytes.v[(values + floatBitsToUint(list[min(i + j, count - 1u)].x) * 8u) * 4u + l]; }
        [[unroll]] for (uint j = 0u; j < VALUES; j++) {
            if (i + j < count) { s += list[i + j].y * vec4(unpack8(int32_t(v[j]))); }
        }
    }
    float most = largest(s);
    o.v[to] = four(s * (127.0 / most));
    if (l == 0u) { os.v[h * CALL + t] = most / (sum * 127.0); }
}
