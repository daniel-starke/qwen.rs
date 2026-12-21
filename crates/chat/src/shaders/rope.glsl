// The rotation of dimensions i and i + 32, i < 32, by c * w(i), where c is
// coordinate i % 3 of the position: its cosines and sines come from two tables, of
// the coordinates up to 1024 and of multiples of 1024, [1024][16] (8 vec4 of
// cosines, 8 of sines): computed here, the angles would be imprecise at large
// coordinates. Behind the first table is where the last 8192 positions stand,
// [8192] (t, h, w, 0): all three the same in text, not so in images.

uvec3 turn(V4 lo, uint p) { return U4(uvec2(lo)).v[16384u + (p & 8191u)].xyz; }

void angle(V4 lo, V4 hi, uint c, uint j, out vec4 co, out vec4 si) {
    uint pl = (c & 1023u) * 16u + j, ph = (c >> 10u) * 16u + j;
    vec4 c0 = lo.v[pl], s0 = lo.v[pl + 8u], c1 = hi.v[ph], s1 = hi.v[ph + 8u];
    co = c0 * c1 - s0 * s1;
    si = s0 * c1 + c0 * s1;
}

// Vec4 i < 16 of a row at coordinates t, `a`, whose partner i ^ 8 is `b`.
vec4 rope(V4 lo, V4 hi, uvec3 t, uint i, vec4 a, vec4 b) {
    uint j = i & 7u;
    vec4 c, s;
    angle(lo, hi, t[j % 3u], j, c, s);
    if (t.x != t.y || t.x != t.z) {
        // (dimension 4 j + k has coordinate (j + k) % 3)
        vec4 c1, s1, c2, s2;
        angle(lo, hi, t[(j + 1u) % 3u], j, c1, s1);
        angle(lo, hi, t[(j + 2u) % 3u], j, c2, s2);
        c = vec4(c.x, c1.y, c2.z, c.w);
        s = vec4(s.x, s1.y, s2.z, s.w);
    }
    return i < 8u ? a * c - b * s : a * c + b * s;
}
