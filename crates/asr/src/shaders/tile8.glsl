// Rows of int8 activations for `few8.glsl` in tiles of 16 rows x 32 elements, each in one piece, those of 16 rows one
// after the other: where elements 4 i .. 4 i + 3 of row r are, in words, of rows of N words.
#define TILED8(r, i, N) (((r) & ~15u) * (N) + ((i) >> 3u) * 128u + ((r) & 15u) * 8u + ((i) & 7u))
// Their scales are [blocks][CALL], a block of 128 elements most often: a subgroup's of vec4.
float largest(vec4 a) {
    a = abs(a);
    return max(subgroupMax(max(max(a.x, a.y), max(a.z, a.w))), 1e-30);
}

uint four(vec4 a) { return pack32(i8vec4(round(a))); }
