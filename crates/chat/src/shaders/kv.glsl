// The keys and values of an attention with a block indexer, int8, a row its elements times
// its scale, in blocks of 4 positions, in three parts one behind the other, each with room for all blocks:
//   keys [block][4][2][256]; values [block][2][256][4], so that a column's values of the 4 positions are neighbours;
//   the rows' scales [block][4][4] f32: of the keys of either head, then of the values, for the 4 positions.
uint64_t scales_at(uint64_t k, uint64_t v) { return 2ul * v - k; }

// Elements 16 i to 16 i + 15 of the keys or values `b`, in fours, and 8 i to 8 i + 7.
void load16(U4 b, uint i, out f16vec4 x[4]) {
    uvec4 w = b.v[i];
    [[unroll]] for (uint j = 0u; j < 4u; j++) { x[j] = f16vec4(unpack8(int(w[j]))); }
}
void load8(V2U b, uint i, out f16vec4 x[2]) {
    uvec2 w = b.v[i];
    x[0] = f16vec4(unpack8(int(w.x)));
    x[1] = f16vec4(unpack8(int(w.y)));
}
