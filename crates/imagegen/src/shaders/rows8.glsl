// Int8 rows of queries and keys, 128 channels in the workgroup's 128 lanes, both at once.
shared vec2 all[128];

// the orthonormal transform of the workgroup's 128 values
vec2 had(vec2 a) {
    [[unroll]] for (uint h = 1u; h < 32u; h *= 2u) {
        vec2 o = subgroupShuffleXor(a, h);
        a = (gl_SubgroupInvocationID & h) == 0u ? a + o : o - a;
    }
    uint l = gl_SubgroupInvocationID, g = gl_SubgroupID;
    all[g * 32u + l] = a;
    barrier();
    vec2 s = vec2(0.0);
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        vec2 o = all[i * 32u + l];
        s += (bitCount(i & g) & 1) == 0 ? o : -o;
    }
    return s * 0.08838834764831845;
}

// this lane's byte and its three neighbours'
uint pack(float a) {
    return subgroupClusteredOr((uint(int(round(a))) & 0xFFu) << (8u * (gl_SubgroupInvocationID & 3u)), 4u);
}

// the lane's values of both rows to theirs of the transformed rows' bytes, four lanes' in each,
// and the rows' scales
uvec2 rows8(inout vec2 r) {
    r = had(r);
    vec2 top = subgroupMax(abs(r));
    barrier();
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = top; }
    barrier();
    top = max(max(max(part[0], part[1]), max(part[2], part[3])) / 127.0, vec2(1e-20));
    uvec2 w = uvec2(pack(r.x / top.x), pack(r.y / top.y));
    r = top;
    return w;
}
