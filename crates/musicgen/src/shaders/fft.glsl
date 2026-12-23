// A transform of N = 2^BITS = 4^i complex values in shared memory, decimated in time, for workgroups of
// 256: `z[i]` takes the value at place turned(i), then turn() makes the inverse transform without its
// 1 / N (of conjugate values the forward one's conjugate). An invocation has the N / 256 values
// LANE + e * 256. Two real signals go through one transform as l + i r.
#define TAU 6.283185307179586
shared vec2 z[N];

vec2 mul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// the digits of 2 bits of `i` the other way round
uint turned(uint i) {
    uint b = bitfieldReverse(i) >> (32u - BITS);
    return (b & 0x555u) << 1u | (b >> 1u & 0x555u);
}

void turn(uint lane) {
    barrier();
    for (uint s = 1u; s < N; s *= 4u) {
        [[unroll]] for (uint e = 0u; e < N / 1024u; e++) {
            uint q = lane + e * 256u, j = q % s, at = q / s * 4u * s + j;
            float w = TAU * float(j) / float(4u * s);
            vec2 a = z[at], b = mul(z[at + s], vec2(cos(w), sin(w)));
            vec2 c = mul(z[at + 2u * s], vec2(cos(2.0 * w), sin(2.0 * w)));
            vec2 d = mul(z[at + 3u * s], vec2(cos(3.0 * w), sin(3.0 * w)));
            vec2 p = a + c, m = a - c, u = b + d, v = vec2(d.y - b.y, b.x - d.x);
            z[at] = p + u;
            z[at + s] = m + v;
            z[at + 2u * s] = p - u;
            z[at + 3u * s] = m - v;
        }
        barrier();
    }
}

// l + i r at a bin, and at its mirror over N / 2, from both signals' values there
vec2 both(vec4 s) { return vec2(s.x - s.w, s.y + s.z); }
vec2 mirrored(vec4 s) { return vec2(s.x + s.w, s.z - s.y); }

// the Hann window
float hann(uint i) {
    float s = sin(TAU / 2.0 * float(i) / float(N));
    return s * s;
}
