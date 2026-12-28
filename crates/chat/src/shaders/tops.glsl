#version 450
#include "common.glsl"
// Of each row of logits `l` [n][4 words] the TOP largest and their places, the largest first and the first of
// equals, to `to` [n][TOP + 1] in host memory, and behind them the sum of e^(v - largest) over the row, with
// `peaks.glsl`'s `p` [n][NP]: no more than TOP blocks of 512 have one of them. The blocks from `a` to `b` were
// not computed.
// Grid: y = rows.
layout(local_size_x = 256) in;
const uint TOP = 16u, BLOCK = 512u, NONE = 0xFFFFFFFFu;
layout(push_constant) uniform Pc { V4 l; V2 p; V2U to; uint words; uint a; uint b; };
// what a lane has: two blocks' largest values, later 32 logits
const uint HAS = 32u, LEAST = 0xFF7FFFFFu;
shared vec2 red[8];
shared uint found[TOP];

float v[HAS];
uint id[HAS];

// The largest of the first `n` values of all lanes and its place, which goes from them.
vec2 take(uint n) {
    float m = uintBitsToFloat(LEAST);
    uint at = NONE;
    for (uint e = 0u; e < n; e++) {
        if (v[e] > m || (v[e] == m && id[e] < at)) { m = v[e]; at = id[e]; }
    }
    float s = subgroupMax(m);
    red[gl_SubgroupID] = vec2(s, uintBitsToFloat(subgroupMin(m == s ? at : NONE)));
    barrier();
    vec2 r = red[0];
    [[unroll]] for (uint j = 1u; j < 8u; j++) {
        bool more = red[j].x > r.x || (red[j].x == r.x && floatBitsToUint(red[j].y) < floatBitsToUint(r.y));
        if (more) { r = red[j]; }
    }
    barrier();
    for (uint e = 0u; e < n; e++) {
        if (id[e] == floatBitsToUint(r.y)) { v[e] = uintBitsToFloat(LEAST); id[e] = NONE; }
    }
    return r;
}

void main() {
    uint t = gl_WorkGroupID.y, i = LANE, np = (words * 4u + BLOCK - 1u) / BLOCK;
    float sums[2];
    [[unroll]] for (uint e = 0u; e < 2u; e++) {
        uint g = e * 256u + i;
        bool on = g < np && (g < a || g >= b);
        vec2 k = on ? p.v[t * np + g] : vec2(uintBitsToFloat(LEAST), 0.0);
        v[e] = k.x;
        id[e] = on ? g : NONE;
        sums[e] = k.y;
    }
    float s0 = v[0], s1 = v[1];
    float first = 0.0;
    for (uint r = 0u; r < TOP; r++) {
        vec2 k = take(2u);
        if (r == 0u) { first = k.x; }
        if (i == 0u) { found[r] = floatBitsToUint(k.y); }
    }
    float s = subgroupAdd(sums[0] * exp(s0 - first) + sums[1] * exp(s1 - first));
    barrier();
    if (gl_SubgroupInvocationID == 0u) { red[gl_SubgroupID].x = s; }
    barrier();
    s = 0.0;
    [[unroll]] for (uint j = 0u; j < 8u; j++) { s += red[j].x; }
    barrier();
    // a lane has a vec4 of every second block, half a block in the 128 lanes of each
    [[unroll]] for (uint e = 0u; e < HAS / 4u; e++) {
        uint g = found[e * 2u + i / 128u], at = g * (BLOCK / 4u) + i % 128u;
        bool on = g != NONE && at < words;
        vec4 k = on ? l.v[t * words + at] : vec4(uintBitsToFloat(LEAST));
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            v[e * 4u + c] = k[c];
            id[e * 4u + c] = on ? at * 4u + c : NONE;
        }
    }
    for (uint r = 0u; r < TOP; r++) {
        vec2 k = take(HAS);
        if (i == 0u) { to.v[t * (TOP + 1u) + r] = floatBitsToUint(k); }
    }
    if (i == 0u) { to.v[t * (TOP + 1u) + TOP] = uvec2(floatBitsToUint(s), 0u); }
}
