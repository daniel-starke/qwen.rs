// Where a block of 4 positions has its keys and values, for calls of a few
// positions. Without a window (`win` = 0) all blocks lie in VRAM in their
// order. Else VRAM holds the last `win` blocks in a ring, and behind it a cache
// whose slots `tab` names (plus 1, 0 = none); the others are in host memory.
// The ring's oldest blocks do not count, so that a sequence can go back a few
// positions: what was written after them took their place.
#define FAR 0x80000000u
#define SPARE 4u

bool in_ring(uint b, uint last, uint win) { return b + win > last + SPARE; }

// The block's place in VRAM, or FAR and its own number. `last`: the call's
// last block.
uint place(U1 tab, uint b, uint last, uint win) {
    if (win == 0u) { return b; }
    if (in_ring(b, last, win)) { return b % win; }
    uint s = tab.v[b];
    return s != 0u ? win + s - 1u : FAR | b;
}
