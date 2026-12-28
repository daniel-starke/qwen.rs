// A trellis code of 4 bits a weight (after CPTC, arXiv 2611.22019). A weight's level depends on 12
// bits: its own 4 and the 8 that follow it in its chain. A chain is every 32nd byte of a group of
// rows, one row after the other: a byte's low half is followed by its high half, that by the next
// byte of the chain, its last byte by itself. So what follows 32 bytes are the next 32 of the row,
// or the first ones of the group's next row. The groups: gate r, r + 16, up r, r + 16; down r,
// r + 16, .. r + 240.
//
// With the window's low byte p and its upper one q (they share 4 bits) the level is
//   ((p << 5 & 0x60) ^ (q >> 1 & 0x7F)) + ((p << 3 & 0x78) ^ (q << 2 & 0x7C)) - 128.
// The sum of the two scrambled numbers is rarely near the ends, as weights are. It takes shifts
// and logic only, so a word computes 2 or 4 levels at once.
#extension GL_EXT_integer_dot_product : require

// the levels of the low and the high half of a byte `v` & 0xFF, `v` >> 8 what follows it, in the
// low bytes of the result's halves
uint pair(uint v) {
    uint z = (v & 0xFFFu) | ((v & 0xFFF0u) << 12u);
    return (((z << 5u) & 0x00600060u) ^ ((z >> 5u) & 0x007F007Fu)) + (((z << 3u) & 0x00780078u) ^ ((z >> 2u) & 0x007C007Cu)) + 0x00800080u;
}
// 4 levels as signed bytes
uint four(uint p, uint q) {
    return ((((p << 5u) & 0x60606060u) ^ ((q >> 1u) & 0x7F7F7F7Fu)) + (((p << 3u) & 0x78787878u) ^ ((q << 2u) & 0x7C7C7C7Cu))) ^ 0x80808080u;
}
// The levels of the codes `a`, which `b` follow: those of the even columns, of the odd ones.
void levels(uvec4 a, uvec4 b, out uvec4 lo, out uvec4 hi) {
    uvec4 m = ((a >> 4u) & 0x0F0F0F0Fu) | ((b << 4u) & 0xF0F0F0F0u);
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        lo[q] = four(a[q], m[q]);
        hi[q] = four(m[q], b[q]);
    }
}
// The product of 32 weights, the codes `v` followed by `n`, with the even and the odd int8 elements.
int product(uvec4 v, uvec4 n, uvec4 xe, uvec4 xo) {
    int s = 0;
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint m = ((v[j] >> 4u) & 0x0F0F0F0Fu) | ((n[j] << 4u) & 0xF0F0F0F0u);
        s += dotPacked4x8EXT(int(four(v[j], m)), int(xe[j])) + dotPacked4x8EXT(int(four(m, n[j])), int(xo[j]));
    }
    return s;
}
