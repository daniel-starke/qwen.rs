// Rows of activations in tiles of 16 rows x 16 elements, each in one piece, those of 16 rows one after the
// other: where element 4 i of row r is, in vec4, of rows of N vec4.
#define TILED(r, i, N) (((r) & ~15u) * (N) + ((i) >> 2u) * 64u + ((r) & 15u) * 4u + ((i) & 3u))
