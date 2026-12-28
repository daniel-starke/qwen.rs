#version 450
#include "common.glsl"
#include "dims.glsl"
#ifdef MID
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#ifdef TC
#include "trellis.glsl"
#include "dense_t.glsl"
#endif
// `mix.glsl` for NP positions, 1 to 8; m is f32. A row of the matrix is only
// 256 bytes, half of what a subgroup loads at once, so a subgroup takes 4
// columns of all 4 streams: its lower half of lanes streams 0 and 1.
// -DLONG: for rows of more than 256, in two turns. A kernel of its own, since the
// driver makes a slower one of a number of turns it is told later.
// TC: the matrix is in the trellis code, one or two codes as in `gemv_t.glsl`. A row of either has
// half as many bytes, so it never needs two turns.
// MID: m is the f16 product's 4 partial sums [NP][4][256] instead, and every
// workgroup computes the inner values from them as `act.glsl` with PRE 2,
// OUT 1 does, to the same bits. Grid: x = W / (4 SG), y = n / NP rounded up:
// the workgroups of y take the positions from y NP on.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint NP = 1;
#ifdef TC
layout(constant_id = 3) const uint CODES = 2;
layout(constant_id = 4) const uint SPAN = 32;
layout(push_constant) uniform Pc { U4 w; F1 rs; V4 m; H1 xn; F1 o; F1 gain; U4 w2; F1 r2; uint n; };
#else
layout(push_constant) uniform Pc { U4 w; F1 rs; V4 m; H1 xn; F1 o; F1 gain; uint n; };
#endif

// the first position of the workgroup
#define Y (gl_WorkGroupID.y * NP)

// vec4 and uvec4 of a row
const uint K4 = RANK / 4u;
#ifdef TC
const uint NQ = RANK / 32u;
#else
const uint NQ = RANK / 16u;
#endif
#ifdef LONG
#define TN 2u
// whether a lane has nothing of turn `k`
#define NONE(k) ((k) * 16u + i >= NQ)
#elif defined(TC)
#define TN 1u
#define NONE(k) (NQ < 16u && i >= NQ)
#else
#define TN 1u
#define NONE(k) false
#endif

#ifdef MID
// `act.glsl`'s block, the subgroups of a block and of a position
layout(constant_id = 2) const uint B = 256;
const uint BS = B < 128u ? 1u : B / 128u;
const uint SGS = (RANK + 127u) / 128u;
// no subgroup is left over, no lane has room for nothing
const bool WHOLE = gl_WorkGroupSize.x / 32u % SGS == 0u;
const bool FULL = SGS * 128u == RANK;
shared vec4 tm[NP * K4];
shared vec4 ex[256u];

// The inner values of all NP positions to `tm`, SGS subgroups a position.
// The silu and the first butterfly are written as the driver compiles them in
// `act.glsl`: other forms round differently.
void inner() {
    uint l = gl_SubgroupInvocationID, s = gl_SubgroupID, h = s % SGS;
    uint i = h * 32u + l;
    for (uint p0 = 0u; p0 < NP; p0 += gl_NumSubgroups / SGS) {
        uint p = p0 + s / SGS;
        bool on = p < NP && (WHOLE || s / SGS < gl_NumSubgroups / SGS);
        vec4 v = vec4(0.0);
        if (on) {
            uint at = 4u * (Y + p) * K4 + i;
            vec4 u = vec4(0.0);
            if (FULL || i < K4) {
                u = m.v[at];
                [[unroll]] for (uint j = 1u; j < 4u; j++) { u += m.v[at + j * K4]; }
            }
            u *= 0.25;
            vec4 r = 1.0 / (1.0 + exp(-u));
            precise float px = u.x * r.x, pz = u.z * r.z;
            precise vec4 b = vec4(fma(u.y, r.y, px), fma(-u.y, r.y, px), fma(u.w, r.w, pz), fma(-u.w, r.w, pz));
            v = vec4(b.xy + b.zw, b.xy - b.zw);
            [[unroll]] for (uint k = 1u; k < 32u; k <<= 1u) {
                if (4u * k < B) {
                    vec4 o = subgroupShuffleXor(v, k);
                    v = (l & k) == 0u ? v + o : o - v;
                }
            }
        }
        ex[s * 32u + l] = v;
        barrier();
        if (on) {
            v = vec4(0.0);
            uint in_b = h % BS;
            for (uint j = 0u; j < BS; j++) {
                vec4 o = ex[(s - in_b + j) * 32u + l];
                v += (bitCount(j & in_b) & 1) == 0 ? o : -o;
            }
            if (FULL || i < K4) { tm[p * K4 + i] = v * inversesqrt(float(B)); }
        }
        barrier();
    }
}
#endif

void main() {
    uint l = gl_SubgroupInvocationID, i = l & 15u, c0 = l / 16u * 2u;
    uint i0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
#ifdef TC
    // [row][stream] of codes and of what follows them, loaded before the inner values are there
    uvec4 wa[8], na[8], wb[8], nb[8];
    float fine[8];
    if (!NONE(0u)) {
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            uint row = (c0 + (j & 1u)) * W + i0 + j / 2u;
            uint at = row * NQ + i, to = follow_at(row, i, NQ, SPAN, 4u * W);
            wa[j] = w.v[at];
            na[j] = w.v[to];
            if (CODES == 2u) {
                wb[j] = w2.v[at];
                nb[j] = w2.v[to];
                fine[j] = r2.v[row];
            }
        }
    }
#ifdef MID
    inner();
#define XV(p, e) tm[(p) * K4 + (e)]
#else
#define XV(p, e) m.v[(Y + p) * K4 + (e)]
#endif
    // [position][column][stream]
    vec4 acc[NP * 4u];
    [[unroll]] for (uint j = 0u; j < NP * 4u; j++) { acc[j] = vec4(0.0); }
    if (!NONE(0u)) {
        vec4 x[NP * 8u];
        [[unroll]] for (uint j = 0u; j < NP * 8u; j++) { x[j] = XV(j / 8u, i * 8u + (j & 7u)); }
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            vec4 q[8];
            levels_of(wa[j], na[j], q);
            if (CODES == 2u) {
                vec4 b[8];
                levels_of(wb[j], nb[j], b);
                add_code(q, b, fine[j]);
            }
            uint c = c0 + (j & 1u);
            [[unroll]] for (uint p = 0u; p < NP; p++) {
                uint a = p * 4u + j / 2u;
                [[unroll]] for (uint e = 0u; e < 8u; e++) { acc[a][c] = add_dot(acc[a][c], q[e], x[p * 8u + e]); }
            }
        }
    }
#else
#ifdef MID
    // the weights, loaded before the inner values are there
    uvec4 wb[8u * TN];
    [[unroll]] for (uint k = 0u; k < TN; k++) {
        if (NONE(k)) { continue; }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            [[unroll]] for (uint c = 0u; c < 2u; c++) { wb[(k * 4u + r) * 2u + c] = w.v[((c0 + c) * W + i0 + r) * NQ + k * 16u + i]; }
        }
    }
    inner();
#define WB(n, r, c) wb[(n * 4u + r) * 2u + c]
#define XV(p, e) tm[(p) * K4 + (e)]
#else
#define WB(n, r, c) w.v[((c0 + c) * W + i0 + r) * NQ + n * 16u + i]
#define XV(p, e) m.v[(Y + p) * K4 + (e)]
#endif
    // [position][column][stream]
    vec4 acc[NP * 4u];
    [[unroll]] for (uint j = 0u; j < NP * 4u; j++) { acc[j] = vec4(0.0); }
    [[unroll]] for (uint k = 0u; k < TN; k++) {
        uint q0 = k * 16u + i;
        if (NONE(k)) { continue; }
        vec4 x[NP * 4u];
        [[unroll]] for (uint j = 0u; j < NP * 4u; j++) { x[j] = XV(j / 4u, q0 * 4u + (j & 3u)); }
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            [[unroll]] for (uint c = 0u; c < 2u; c++) {
                uvec4 b = WB(k, r, c);
                [[unroll]] for (uint j = 0u; j < 4u; j++) {
                    vec4 q = vec4(unpack8(int(b[j])));
                    [[unroll]] for (uint p = 0u; p < NP; p++) {
                        uint a = p * 4u + r;
                        acc[a][c0 + c] = add_dot(acc[a][c0 + c], q, x[p * 4u + j]);
                    }
                }
            }
        }
    }
#endif
    [[unroll]] for (uint p = 0u; p < NP; p++) {
        [[unroll]] for (uint r = 0u; r < 4u; r++) {
            vec4 g = subgroupAdd(acc[p * 4u + r]);
            if (l == r && Y + p < n) {
                float s = 0.0;
                [[unroll]] for (uint c = 0u; c < 4u; c++) {
                    uint at = c * W + i0 + r;
                    s += float(xn.v[(Y + p) * 4u * W + at]) * gain.v[at] / (1.0 + exp(-g[c] * rs.v[at]));
                }
                o.v[(Y + p) * W + i0 + r] = 0.25 * s;
            }
        }
    }
}
