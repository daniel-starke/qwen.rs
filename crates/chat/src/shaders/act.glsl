#version 450
#include "common.glsl"
#include "dims.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// The input of a matrix [n][K]: its values by PRE, their orthonormal Hadamard
// transform over blocks of B values, stored by OUT. A lane has V vec4 of a
// row, every SGS subgroups; what is behind the row's end stays out.
//   PRE 0  a
//       1  a, bf16
//       2  silu(a / 4): a hyper-connection's inner values, a in 4 parts to add
//       3  the delta-net's gated norm: each head of 128 of `a` RMS-normalized,
//          times c [128] and sigmoid(b)
//       4  the attention's gate: a [16][256] times sigmoid(b), b the upper
//          halves of the query projection's [16][2][256]
//       5  silu(a) b, the whole row times sw: the shared expert
//       6  a, and sw = sigmoid(a . c): its switch
//       7  a, of the routed experts' down matrices
//       8  a, f16: the same for a piece
//       9  with -DNORM: a, the whole row RMS-normalized, times c
//       10 with -DNORM: 3 with silu(b) in place of sigmoid(b)
//       11 with -DNORM: 9 of a + b, which becomes a
//       12 with -DPOST: a times sigmoid(b)
//       13 with -DPOST: 9 of a + the row b RMS-normalized (with POST_EPS) and times sw [K], which
//          becomes a
//   OUT 0  int8 with a scale per row, `ts` (times sw with PRE 5)
//       1  f32
//       2  f16
//       3  int8 to `q`, of every 32 elements the even ones first, the scales to `ts`; f32 to
//          `o` too unless it is null
//       4  the same with int8 in place of the f32
// With -DSUMS, OUT 0 only: also the sums of each 256 of the int8 values, [K / 256][XS] by position,
// to `sw`, which no PRE of these reads.
// Grid: y = positions.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint SGS = 16;
layout(constant_id = 2) const uint PRE = 0;
layout(constant_id = 3) const uint OUT = 0;
layout(constant_id = 4) const uint K = 2048;
layout(constant_id = 5) const uint B = 2048;
layout(constant_id = 6) const uint V = 1;
#ifdef SUMS
layout(constant_id = 7) const uint XS = 1152;
#endif
// vec4 of a row, subgroups a block takes
const uint K4 = K / 4u;
const uint BS = B < 128u ? 1u : B / 128u;
// the lanes have more room than a row; only then they are asked whether they
// have a part of it, which would keep the driver from fusing operations
const bool LOOSE = V * SGS * 128u != K;
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer U2 { uint16_t v[]; };
layout(push_constant) uniform Pc { V4 a; V4 b; V4 c; U1 o; F1 ts; F1 sw; U2 q; };
shared vec4 ex[V * SGS * 32u];
shared float mx[SGS];
#ifdef SUMS
shared int sums[V * SGS];
#endif

#ifdef POST
#define WHOLE PRE == 9u || PRE == 11u || PRE == 13u
#else
#define WHOLE PRE == 9u || PRE == 11u
#endif

vec4 sig(vec4 v) { return 1.0 / (1.0 + exp(-v)); }

// The transform's matrix is a product over the index bits: the two lowest
// within a vec4, five across the lanes, the rest across the subgroups.
void hadamard(inout vec4 a[V]) {
    uint l = gl_SubgroupInvocationID, s = gl_SubgroupID;
    [[unroll]] for (uint u = 0u; u < V; u++) {
        vec4 v = a[u];
        v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = vec4(v.xy + v.zw, v.xy - v.zw);
        [[unroll]] for (uint b = 1u; b < 32u; b <<= 1u) {
            if (4u * b < B) {
                vec4 o = subgroupShuffleXor(v, b);
                v = (l & b) == 0u ? v + o : o - v;
            }
        }
        ex[(u * SGS + s) * 32u + l] = v;
    }
    barrier();
    [[unroll]] for (uint u = 0u; u < V; u++) {
        uint at = u * SGS + s, in_b = at % BS;
        vec4 v = vec4(0.0);
        for (uint j = 0u; j < BS; j++) {
            vec4 o = ex[(at - in_b + j) * 32u + l];
            v += (bitCount(j & in_b) & 1) == 0 ? o : -o;
        }
        a[u] = v * inversesqrt(float(B));
    }
}

void main() {
    uint t = gl_WorkGroupID.y, i = LANE;
    vec4 v[V];
#ifdef NORM
    // (before the row's sum: behind it they would be waited for once more)
    vec4 w[V];
    if (WHOLE) {
        [[unroll]] for (uint u = 0u; u < V; u++) { w[u] = c.v[LOOSE ? min(u * SGS * 32u + i, K4 - 1u) : u * SGS * 32u + i]; }
    }
#endif
    [[unroll]] for (uint u = 0u; u < V; u++) {
        uint e = u * SGS * 32u + i, at = t * K4 + e;
        if (LOOSE) { v[u] = vec4(0.0); }
        if (LOOSE && e >= K4) { continue; }
        if (PRE == 1u) {
            U1 b16 = U1(uvec2(a));
            uvec2 h = uvec2(b16.v[2u * at], b16.v[2u * at + 1u]);
            v[u] = uintBitsToFloat(uvec4(h.x << 16u, h.x & 0xFFFF0000u, h.y << 16u, h.y & 0xFFFF0000u));
        } else if (PRE == 8u) {
            v[u] = vec4(H4(uvec2(a)).v[at]);
        } else {
            v[u] = a.v[PRE == 2u ? 4u * t * K4 + e : at];
        }
        if (PRE == 2u) {
            [[unroll]] for (uint j = 1u; j < 4u; j++) { v[u] += a.v[(4u * t + j) * K4 + e]; }
            v[u] *= 0.25;
            v[u] *= sig(v[u]);
        } else if (PRE == 4u) {
            v[u] *= sig(b.v[t * HQ * 128u + (e / 64u) * 128u + 64u + e % 64u]);
        } else if (PRE == 5u) {
            v[u] *= sig(v[u]) * b.v[at];
        }
#ifdef POST
        if (PRE == 12u) { v[u] *= sig(b.v[at]); }
#endif
    }
    if (PRE == 3u) {
        // (a head is a subgroup)
        [[unroll]] for (uint u = 0u; u < V; u++) {
            float s = subgroupAdd(dot(v[u], v[u]));
            v[u] *= inversesqrt(s / 128.0 + EPS) * c.v[gl_SubgroupInvocationID] * sig(b.v[t * K4 + u * SGS * 32u + i]);
        }
    } else if (PRE == 6u) {
        float q = 0.0;
        [[unroll]] for (uint u = 0u; u < V; u++) { q += dot(v[u], c.v[LOOSE ? min(u * SGS * 32u + i, K4 - 1u) : u * SGS * 32u + i]); }
        mx[gl_SubgroupID] = subgroupAdd(q);
        barrier();
        if (i == 0u) {
            float s = 0.0;
            for (uint j = 0u; j < SGS; j++) { s += mx[j]; }
            sw.v[t] = 1.0 / (1.0 + exp(-s));
        }
        barrier();
    }
#ifdef POST
    if (PRE == 13u) {
        vec4 p[V], f[V];
        float q = 0.0;
        [[unroll]] for (uint u = 0u; u < V; u++) {
            uint e = u * SGS * 32u + i;
            p[u] = LOOSE && e >= K4 ? vec4(0.0) : b.v[t * K4 + e];
            f[u] = V4(uvec2(sw)).v[LOOSE ? min(e, K4 - 1u) : e];
            q += dot(p[u], p[u]);
        }
        mx[gl_SubgroupID] = subgroupAdd(q);
        barrier();
        float s = 0.0;
        for (uint j = 0u; j < SGS; j++) { s += mx[j]; }
        barrier();
        s = inversesqrt(s / float(K) + POST_EPS);
        [[unroll]] for (uint u = 0u; u < V; u++) {
            uint e = u * SGS * 32u + i;
            if (LOOSE && e >= K4) { continue; }
            v[u] += p[u] * s * f[u];
            a.v[t * K4 + e] = v[u];
        }
    }
#endif
#ifdef NORM
    if (PRE == 11u) {
        [[unroll]] for (uint u = 0u; u < V; u++) {
            uint e = u * SGS * 32u + i, at = t * K4 + e;
            if (LOOSE && e >= K4) { continue; }
            v[u] += b.v[at];
            a.v[at] = v[u];
        }
    }
    if (PRE == 10u) {
        [[unroll]] for (uint u = 0u; u < V; u++) {
            float s = subgroupAdd(dot(v[u], v[u]));
            vec4 g = b.v[t * K4 + u * SGS * 32u + i];
            v[u] *= inversesqrt(s / 128.0 + EPS) * c.v[gl_SubgroupInvocationID] * g * sig(g);
        }
    } else if (WHOLE) {
        float q = 0.0;
        [[unroll]] for (uint u = 0u; u < V; u++) { q += dot(v[u], v[u]); }
        mx[gl_SubgroupID] = subgroupAdd(q);
        barrier();
        float s = 0.0;
        for (uint j = 0u; j < SGS; j++) { s += mx[j]; }
        barrier();
        s = inversesqrt(s / float(K) + EPS);
        [[unroll]] for (uint u = 0u; u < V; u++) { v[u] *= s * w[u]; }
    }
#endif
    hadamard(v);
    float f = PRE == 5u ? sw.v[t] : 1.0, m = 1e-20;
    if (OUT == 0u || OUT >= 3u) {
        vec4 m4 = vec4(0.0);
        [[unroll]] for (uint u = 0u; u < V; u++) { m4 = max(m4, abs(v[u])); }
        mx[gl_SubgroupID] = subgroupMax(max(max(m4.x, m4.y), max(m4.z, m4.w)));
        barrier();
        for (uint j = 0u; j < SGS; j++) { m = max(m, mx[j]); }
        if (i == 0u) { ts.v[t] = m / 127.0 * f; }
    }
    [[unroll]] for (uint u = 0u; u < V; u++) {
        uint e = u * SGS * 32u + i, at = t * K4 + e;
        if (LOOSE && e >= K4) { continue; }
        if (OUT == 1u) {
            V4(uvec2(o)).v[at] = v[u] * f;
        } else if (OUT == 2u) {
            H4(uvec2(o)).v[at] = f16vec4(v[u] * f);
        } else {
            if (OUT == 3u && any(notEqual(uvec2(o), uvec2(0u)))) { V4(uvec2(o)).v[at] = v[u] * f; }
            i8vec4 b = i8vec4(roundEven(v[u] * (127.0 / m)));
            if (OUT >= 3u) {
                uint to = (at & ~7u) * 2u + (at & 7u);
                q.v[to] = pack16(u8vec2(b.xz));
                q.v[to + 8u] = pack16(u8vec2(b.yw));
            }
            if (OUT != 3u) {
                o.v[at] = pack32(b);
#ifdef SUMS
                sums[u * SGS + gl_SubgroupID] = subgroupAdd(int(b.x) + int(b.y) + int(b.z) + int(b.w));
#endif
            }
        }
    }
#ifdef SUMS
    // (a block is two subgroups' part)
    barrier();
    if (gl_SubgroupInvocationID == 0u) {
        [[unroll]] for (uint u = 0u; u < V; u++) {
            uint at = u * SGS + gl_SubgroupID;
            if (at % 2u == 0u) { U1(uvec2(sw)).v[(at / 2u) * XS + t] = uint(sums[at] + sums[at + 1u]); }
        }
    }
#endif
}
