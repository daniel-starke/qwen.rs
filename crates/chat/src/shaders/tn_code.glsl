// Ternary weights in the order of the cooperative matrices that the lanes of a subgroup fill, five
// trits a byte. Per 16 rows and pair of blocks of 256 columns there are 104 uvec4: [3][32 lanes],
// then a word for each lane. A lane has in both blocks the weight bytes of 8 products of 16 x 32
// (rows l / 4 and l / 4 + 8, columns 4 (l % 4) ..+3 and those + 16 of a product's 32), 4 words of
// 4 a product. Words 0 to 29 of a block's 32 are digits (trit + 1, the first the highest) of its 6
// words of five; the last two are in the lane's single word, 2 bits a weight.
const uint PAIR = 104u;

// Word e (0..31, in order) of block `be` of a pair: the next trits of its words of five `ev`, `od`
// (their even and odd bytes; `hp`: the high bytes before), else from the 2-bit word `c2`.
uint word(uint e, uint be, uint c2, inout uint ev[6], inout uint od[6], inout uint hp[6]) {
    if (e >= 30u) { return (c2 >> (2u * (2u * be + e - 30u))) & 0x03030303u; }
    uint k = e / 5u;
    ev[k] *= 3u;
    od[k] *= 3u;
    uint h = ((ev[k] >> 8u) & 0x00FF00FFu) | (od[k] & 0xFF00FF00u);
    uint t = h - 3u * hp[k];
    hp[k] = h;
    return t;
}
