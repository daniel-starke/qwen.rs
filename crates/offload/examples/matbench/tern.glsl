#version 450
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// GEMV of ternary weights (-1, 0, 1, a scale per 256) with int8 activations
// for NP positions (`matbench tern`). A row is its blocks one after the
// other, WB words each:
//
//   FMT 0  TQ1_0's bytes as stored: qs[48] and qh[4] as 13 words; trit n of
//          byte c is ((c 3^n mod 256) 3) >> 8, codes 0..2 for -1..1
//   FMT 1  2-bit codes 0..2, 16 words: bits 2j of word k are x word 16 j + k
//   FMT 2  +1 then -1 bit planes, 8 words each: bit i of word k is element 32 k + i
//   FMT 3  FMT 1's words, a lane takes words k and k + 8 of a block
//
// Codes with an offset subtract their elements' sum of x. A lane takes a word
// of a block (FMT 0, 1) or a word of both planes (FMT 2), loads the x words
// it meets once and uses them for the subgroup's R rows. The positions run in
// chunks of NC (its x words live only for the chunk), the R rows' weight
// words and scales are loaded once per step for all chunks.
// Grid: x = rows / (R subgroups per workgroup).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint NP = 1;
layout(constant_id = 3) const uint FMT = 0;
layout(constant_id = 4) const uint R = 4;
layout(constant_id = 5) const uint NC = 8;
layout(set = 0, binding = 0, std430) readonly buffer W { uint w[]; };
layout(set = 0, binding = 1, std430) readonly buffer D { float d[]; };
layout(set = 0, binding = 2, std430) readonly buffer X { int x[]; };
layout(set = 0, binding = 3, std430) readonly buffer Xs { int xs[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 5, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint rows; };

const uint NB = K / 256u;
const uint WB = FMT == 0u ? 13u : 16u;
const uint KW = K / 4u;
// x words of a lane's word
const uint NX = FMT == 0u ? 5u : FMT == 1u ? 4u : 8u;
// lanes of a block
const uint LB = FMT >= 2u ? 8u : WB;

// The codes 0..2 of trit n of the 4 bytes of v.
uint trits(uint v, uint n) {
    const uint p = n == 0u ? 1u : n == 1u ? 3u : n == 2u ? 9u : n == 3u ? 27u : 81u;
    uint e = v & 0x00FF00FFu, o = (v >> 8u) & 0x00FF00FFu;
    e = (((e * p) & 0x00FF00FFu) * 3u >> 8u) & 0x00030003u;
    o = (((o * p) & 0x00FF00FFu) * 3u >> 8u) & 0x00030003u;
    return e | (o << 8u);
}

void main() {
    uint l = gl_SubgroupInvocationID;
    uint r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * R;
    float acc[R][NP];
    [[unroll]] for (uint r = 0u; r < R; r++) {
        [[unroll]] for (uint p = 0u; p < NP; p++) { acc[r][p] = 0.0; }
    }
    // units: (block, lane of the block); FMT 0 has 13 a block, so some lanes idle
    const uint PER = 32u / LB, STEPS = (NB + PER - 1u) / PER;
    uint lb = l % LB, bl = l / LB;
    bool live = bl < PER;
    const uint CH = NP < NC ? NP : NC, NCH = NP / CH;
    for (uint s = 0u; s < STEPS; s++) {
        uint b = s * PER + bl;
        bool on = live && b < NB;
        uint bc = on ? b : 0u;
        uint wv[R][FMT >= 2u ? 2 : 1];
        float sc[R];
        [[unroll]] for (uint r = 0u; r < R; r++) {
            uint blk = (r0 + r) * NB + bc;
            sc[r] = on ? d[blk] : 0.0;
            if (FMT == 0u) { wv[r][0] = w[blk * 13u + lb]; }
            else if (FMT == 1u) { wv[r][0] = w[blk * 16u + lb]; }
            else { wv[r][0] = w[blk * 16u + lb]; wv[r][FMT >= 2u ? 1 : 0] = w[blk * 16u + 8u + lb]; }
        }
        [[unroll]] for (uint c = 0u; c < NCH; c++) {
            int xv[NX][CH];
            int xsum[CH];
            [[unroll]] for (uint q = 0u; q < CH; q++) {
                uint base = (c * CH + q) * KW + bc * 64u;
                xsum[q] = 0;
                [[unroll]] for (uint n = 0u; n < NX; n++) {
                    uint xw = FMT == 0u ? (lb < 8u ? n * 8u + lb : lb < 12u ? 40u + n * 4u + (lb - 8u) : 60u + min(n, 3u))
                            : FMT == 1u ? n * 16u + lb : FMT == 3u ? (n & 3u) * 16u + (n >> 2u) * 8u + lb : lb * 8u + n;
                    int v = x[base + xw];
                    // (qh has 4 trits: its fifth x word stays out)
                    if (FMT == 0u && lb == 12u && n == 4u) { v = 0; }
                    xv[n][q] = v;
                    if (FMT != 2u) { xsum[q] += dotPacked4x8EXT(0x01010101, v); }
                }
            }
            [[unroll]] for (uint r = 0u; r < R; r++) {
                int sm[CH];
                [[unroll]] for (uint q = 0u; q < CH; q++) { sm[q] = 0; }
                if (FMT == 0u) {
                    [[unroll]] for (uint n = 0u; n < 5u; n++) {
                        int t = int(trits(wv[r][0], n));
                        [[unroll]] for (uint q = 0u; q < CH; q++) { sm[q] += dotPacked4x8EXT(t, xv[n][q]); }
                    }
                } else if (FMT == 1u) {
                    [[unroll]] for (uint j = 0u; j < 4u; j++) {
                        int t = int((wv[r][0] >> (2u * j)) & 0x03030303u);
                        [[unroll]] for (uint q = 0u; q < CH; q++) { sm[q] += dotPacked4x8EXT(t, xv[j][q]); }
                    }
                } else if (FMT == 3u) {
                    [[unroll]] for (uint h = 0u; h < 2u; h++) {
                        [[unroll]] for (uint j = 0u; j < 4u; j++) {
                            int t = int((wv[r][FMT >= 2u ? h : 0] >> (2u * j)) & 0x03030303u);
                            [[unroll]] for (uint q = 0u; q < CH; q++) { sm[q] += dotPacked4x8EXT(t, xv[h * 4u + j][q]); }
                        }
                    }
                } else {
                    [[unroll]] for (uint j = 0u; j < 8u; j++) {
                        uint a = (((wv[r][0] >> (4u * j)) & 15u) * 0x00204081u) & 0x01010101u;
                        uint m = (((wv[r][FMT >= 2u ? 1 : 0] >> (4u * j)) & 15u) * 0x00204081u) & 0x01010101u;
                        int t = int(a | (m * 255u));
                        [[unroll]] for (uint q = 0u; q < CH; q++) { sm[q] += dotPacked4x8EXT(t, xv[j][q]); }
                    }
                }
                [[unroll]] for (uint q = 0u; q < CH; q++) {
                    acc[r][c * CH + q] += float(sm[q] - (FMT == 2u ? 0 : xsum[q])) * sc[r];
                }
            }
        }
    }
    [[unroll]] for (uint r = 0u; r < R; r++) {
        [[unroll]] for (uint p = 0u; p < NP; p++) {
            float v = subgroupAdd(acc[r][p]);
            if (l == 0u) { y[p * rows + r0 + r] = v * ts[p]; }
        }
    }
}
