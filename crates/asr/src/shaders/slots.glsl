// A piece that is being written down has a slot. Of what the decoder hears it has int8 keys and values, for each layer
// [2][8][HEARD][128], those of the keys turned in blocks of 32 rows, [8][32][16 bytes], then a scale f32 for each row
// of a head, [2][8][HEARD]: where a layer's are, in 16 bytes. Of its own tokens it has [layer][2][4][LONG][128] f16,
// the keys of a layer first: where a layer's are, in heads.
#define HEARD 448u
#define LONG 512u
#define SOUND(slot, layer) (((slot) * 8u + (layer)) * (16u * HEARD * 33u / 4u))
#define OWN(slot, layer) (((slot) * 8u + (layer)) * 8u)
// A row of a call: the slot, the token's place in the text, the rows that its piece has (none: no token), the
// token, or with this bit the row of the call before whose best token it is.
#define LAST 0x80000000u
// Rows of a call at most:
#define CALL 256u
