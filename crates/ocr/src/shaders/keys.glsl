// Keys and values lie in pages of PG positions, each for all layers: [layer][2][8][PG][128] f16, the keys
// of a layer first, the positions of a head in tiles (`tile.glsl`). A table has the pages' addresses.
#define PG 256u
// values behind the keys, in elements
#define VALS (8u * PG * 128u)
