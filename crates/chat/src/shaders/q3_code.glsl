// A matrix of Q3_K blocks (256 weights: 16 parts of 16 with a signed 6-bit scale each, times the
// block's f16 scale; a weight is a 3-bit number - 4) for subgroups that take 32 rows and a block a
// turn: per turn 228 uvec4. Lane l has in rows 8 q + l / 4, q = 0..3, the quarter l % 4 of the
// block:
//   [4 q][32 l] the low two bits, a word a part: bits 2 j of byte i are weight 4 j + i
//   [2][32 l]   the high bits, for q = 0, 1 and 2, 3 two words of two parts: bit 4 (part % 2) + j
//               of byte i
//   [32 l]      for each q the four parts' scales, 6 bits each
//   [4]         the rows' scales, f16
const uint TURN = 228u;
