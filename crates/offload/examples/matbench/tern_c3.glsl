#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_control_flow_attributes : require
#pragma use_vulkan_memory_model
// `tern_cl.glsl` with the codes in base 3 (`matbench tern`, FMT 7): 1.625
// bits a weight. Fragments, x order and the products m = 0..7 of a block are
// `tern_cl.glsl`'s; a lane's A elements of a block are 32 words of four
// (E = 4 m + word of the fragment).
//
// -DSM (FMT 8): neither fragment is filled element by element (the compiler
// rebuilds each register byte by byte): a lane stores its 64 bytes of x of a
// block (position l / 4, from 64 (l % 4)) into shared memory once, B of
// product m is loaded from there (x elements 32 m ..+31), and per product a
// lane stores its four decoded words as bytes 16 l ..+15 of A (row l / 2,
// columns 16 (l % 2) ..+15, two buffers in turn), from which A is loaded.
// A's row l / 2, column 16 (l % 2) + q thus pairs with x element
// 32 m + 16 (l % 2) + q. -DSB (FMT 9): x as with SM, A filled by the lanes
// (rows l / 4 and + 8, columns 4 (l % 4) and + 16 of x elements 32 m ..). Per pair of blocks a lane has 12 words of
// five trits a byte (TQ1_0's code: trit n of byte c is ((c 3^n) mod 256 3) >> 8,
// taken in order n = 0..4: with H the high byte of each 16-bit half of c 3^(n+1)
// (below 65536 up to n = 4), trit n is H(n) - 3 H(n - 1), no borrows between bytes),
// which hold E = 0..29 of both blocks (word F / 5, trit F % 5 for F = 30 block
// + E), and one word of 2-bit codes for E = 30, 31 (bits 2 (2 block + E - 30)).
// Per pair: [3][32 lanes] uvec4, then the 32 lanes' 2-bit words (8 uvec4).
//
// A subgroup takes BR tiles of 16 rows: a block's 8 B matrices (x) are
// filled once for all of them. The SG subgroups of a workgroup take the same
// rows and consecutive pairs of blocks; their f32 sums are joined in
// subgroup order.
// Grid: x = rows / (16 BR).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
layout(constant_id = 2) const uint BR = 1;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
// scales [K / 256][rows]
layout(set = 0, binding = 1, std430) readonly buffer D { float d[]; };
// int8 activations [8][K]
layout(set = 0, binding = 2, std430) readonly buffer X { uvec4 x[]; };
// block sums of x [K / 256][8]
layout(set = 0, binding = 3, std430) readonly buffer Xs { int xs[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 5, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint rows; };

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define IAC coopmat<int32_t, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define FAC coopmat<float, gl_ScopeSubgroup, 16, 8, gl_MatrixUseAccumulator>
#define AM coopmat<uint8_t, gl_ScopeSubgroup, 16, 32, gl_MatrixUseA>
#define BM coopmat<int8_t, gl_ScopeSubgroup, 32, 8, gl_MatrixUseB>

const uint NB = K / 256u, NPR = NB / 2u, SG = gl_WorkGroupSize.x / 32u;
shared float red[SG * BR * 128u];
#if defined(SM) || defined(SB)
// a subgroup's x of a block [8 positions][16 uvec4]
shared uvec4 xsm[SG * 128u];
#endif
#ifdef SM
// a subgroup's two A matrices [16 rows][2 uvec4]
shared uvec4 asm_[SG * 64u];
#endif

// Element word e (0..31) of block be of a pair: the next trit of its word of
// five (e < 30), else from the 2-bit word c2.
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

void main() {
    uint g = gl_SubgroupID, l = gl_SubgroupInvocationID;
    uint rt0 = gl_WorkGroupID.x * BR;
    uint p0 = g * NPR / SG, p1 = (g + 1u) * NPR / SG;
    // this lane's 64 bytes of a block: position l / 4, from 64 (l % 4)
    uint xb = ((l / 4u) * K + (l % 4u) * 64u) / 16u;
    FAC acc[BR];
    [[unroll]] for (uint i = 0u; i < BR; i++) { acc[i] = FAC(0.0); }
    for (uint pr = p0; pr < p1; pr++) {
        [[unroll]] for (uint be = 0u; be < 2u; be++) {
            uint b = 2u * pr + be;
            uvec4 xv[4];
            [[unroll]] for (uint n = 0u; n < 4u; n++) { xv[n] = x[xb + b * 16u + n]; }
            BM bx[8];
#if defined(SM) || defined(SB)
            // the previous block's B loads are done before x is overwritten
            subgroupBarrier();
            [[unroll]] for (uint n = 0u; n < 4u; n++) { xsm[g * 128u + l * 4u + n] = xv[n]; }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            [[unroll]] for (uint m = 0u; m < 8u; m++) { coopMatLoad(bx[m], xsm, g * 128u + 2u * m, 16u, CM); }
#else
            [[unroll]] for (uint m = 0u; m < 8u; m++) {
                [[unroll]] for (uint q = 0u; q < 8u; q++) {
                    uint wd = xv[m / 2u][(m % 2u) * 2u + q / 4u];
                    bx[m][q] = int8_t(wd >> (8u * (q % 4u)));
                }
            }
#endif
            IAC xsum;
            // stride 0: every row is the 8 positions' block sums
            coopMatLoad(xsum, xs, b * 8u, 0u, RM);
            [[unroll]] for (uint i = 0u; i < BR; i++) {
                uint wb = ((rt0 + i) * NPR + pr) * 104u;
                uint c2 = w[wb + 96u + l / 4u][l % 4u];
                // the block's 6 words of trits (words 6 be ..+5 of the pair),
                // split into their even and odd bytes
                uint ev[6], od[6], hp[6];
                [[unroll]] for (uint kk = 0u; kk < 6u; kk++) {
                    uint k = 6u * be + kk;
                    uint v = w[wb + (k / 4u) * 32u + l][k % 4u];
                    ev[kk] = v & 0x00FF00FFu;
                    od[kk] = (v >> 8u) & 0x00FF00FFu;
                    hp[kk] = 0u;
                }
                IAC s = IAC(0);
                [[unroll]] for (uint m = 0u; m < 8u; m++) {
                    AM a;
#ifdef SM
                    uvec4 tw;
                    [[unroll]] for (uint wd = 0u; wd < 4u; wd++) { tw[wd] = word(4u * m + wd, be, c2, ev, od, hp); }
                    // buffer m % 2: its load two products ago is done
                    uint ab = g * 64u + (m % 2u) * 32u;
                    subgroupBarrier();
                    asm_[ab + l] = tw;
                    subgroupMemoryBarrierShared();
                    subgroupBarrier();
                    coopMatLoad(a, asm_, ab, 2u, RM);
#else
                    [[unroll]] for (uint wd = 0u; wd < 4u; wd++) {
                        uint t = word(4u * m + wd, be, c2, ev, od, hp);
                        [[unroll]] for (uint by = 0u; by < 4u; by++) { a[4u * wd + by] = uint8_t(t >> (8u * by)); }
                    }
#endif
                    s = coopMatMulAdd(a, bx[m], s);
                }
                FAC sc;
                coopMatLoad(sc, d, b * rows + (rt0 + i) * 16u, 0u, CM);
                acc[i] = acc[i] + FAC(s - xsum) * sc;
            }
        }
    }
    [[unroll]] for (uint i = 0u; i < BR; i++) { coopMatStore(acc[i], red, (g * BR + i) * 128u, 16u, CM); }
    barrier();
    for (uint t = gl_LocalInvocationID.x; t < BR * 128u; t += gl_WorkGroupSize.x) {
        uint i = t / 128u, e = t % 128u;
        float v = 0.0;
        [[unroll]] for (uint n = 0u; n < SG; n++) { v += red[(n * BR + i) * 128u + e]; }
        uint p = e / 16u, r = e % 16u;
        y[p * rows + (rt0 + i) * 16u + r] = v * ts[p];
    }
}
