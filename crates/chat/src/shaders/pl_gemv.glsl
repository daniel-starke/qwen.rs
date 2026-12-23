#version 450
#include "common.glsl"
#include "trellis.glsl"
// `pl_gemm.glsl`'s products for NP positions, 1 to 8, bit by bit the same: the sums are integers.
// A subgroup takes R rows, 2 or 4, its lanes 32 weights of each.
// Grid: x = rows / (R SG).
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint K = 5120;
const uint SPAN = K > 4096u ? 1u : K > 2048u ? 2u : K > 1024u ? 4u : 8u;
layout(constant_id = 2) const uint NP = 1;
layout(constant_id = 3) const bool HALF = false;
layout(constant_id = 4) const uint R = 4;
layout(push_constant) uniform Pc { U4 w; F1 rs; U4 x; F1 ts; F1 y; uint rows; };

// Steps of a row's 32 lanes whose loads go out together: a row of 2048 is two of them, and the second would
// wait for its own. More positions take the registers for that.
const uint AHEAD = NP > 2u ? 1u : K == 2048u ? 2u : 1u;

void main() {
    uint l = gl_SubgroupInvocationID, r0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * R;
    const uint nq = K / 32u;
    ivec4 acc[NP];
    [[unroll]] for (uint p = 0u; p < NP; p++) { acc[p] = ivec4(0); }
    for (uint i0 = l; i0 < nq; i0 += AHEAD * 32u) {
        uvec4 xe[AHEAD * NP], xo[AHEAD * NP], v[AHEAD * R], n[AHEAD * R];
        [[unroll]] for (uint h = 0u; h < AHEAD; h++) {
            uint i = i0 + h * 32u;
            [[unroll]] for (uint p = 0u; p < NP; p++) {
                xe[h * NP + p] = x.v[(p * nq + i) * 2u];
                xo[h * NP + p] = x.v[(p * nq + i) * 2u + 1u];
            }
            [[unroll]] for (uint r = 0u; r < R; r++) {
                // (a chain's last byte follows itself)
                uint at = (r0 + r) * nq + i, to = i + 2u < nq ? at + 2u : at;
                if (SPAN > 1u && i + 2u >= nq && ((r0 + r) / 16u + 1u) % SPAN != 0u) { to = at + 2u + 15u * nq; }
                v[h * R + r] = w.v[at];
                n[h * R + r] = w.v[to];
            }
        }
        [[unroll]] for (uint h = 0u; h < AHEAD; h++) {
            [[unroll]] for (uint r = 0u; r < R; r++) {
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    uint a = v[h * R + r][j], b = n[h * R + r][j];
                    uint m = ((a >> 4u) & 0x0F0F0F0Fu) | ((b << 4u) & 0xF0F0F0F0u);
                    int e = int(four(a, m)), o = int(four(m, b));
                    [[unroll]] for (uint p = 0u; p < NP; p++) {
                        acc[p][r] += dotPacked4x8EXT(e, int(xe[h * NP + p][j])) + dotPacked4x8EXT(o, int(xo[h * NP + p][j]));
                    }
                }
            }
        }
    }
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        ivec4 s = subgroupAdd(acc[p]);
        if (l < R) {
            precise float o = float(s[l]) * rs.v[r0 + l];
            o = o * ts.v[p];
            uint at = p * rows + r0 + l;
            if (HALF) { H1(uvec2(y)).v[at] = float16_t(o); } else { y.v[at] = o; }
        }
    }
}
