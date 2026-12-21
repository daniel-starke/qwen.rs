// The level of a 12-bit window of the trellis code (`quant::trellis::level`); `levels.glsl`
// compares it and the engine's decoder with that over all windows.
float level(uint v) {
    uint p = v & 255u, q = (v >> 4u) & 255u;
    uint a = ((p << 5u) & 0x60u) ^ ((q >> 1u) & 0x7Fu);
    uint b = ((p << 3u) & 0x78u) ^ ((q << 2u) & 0x7Cu);
    return float(int(a + b) - 128);
}
