#version 450
#include "../../../chat/src/shaders/common.glsl"
// The activations of an int8 product (`mul_i.glsl`): what comes before it, the orthonormal
// Walsh-Hadamard transform of each 2^LB of the row's K elements, and the rounding to int8 with
// one scale a row, the row's largest element at 127: `o` [n][K], `ts` [n]. F times the scales
// keeps the product's results within f16.
//   (none)       f16 rows `x` as they are
//   -DLN         the residual `x` f32 through a block's modulated layer norm:
//                LN(x) * (1 + s), the norm without weight or bias
//   -DRMS        or through a modulated RMSNorm: RMSNorm(x) w (1 + s[1]) + s[0], `s` [2][K]
//   -DGATE       with either one: before that the product `y` f16 is added to the residual:
//                x += g * y * B, B the factor its scales had the inverse of
//   -DGLU        the SwiGLU of `x` [n][2][K] f16 (gate, then up): silu(gate) * up
// The transform takes rounds of radix 16, the first one on the elements as loaded, the
// last one on 16 neighbours, which stay with their lane, between them what bits are left.
// Grid: y = rows.
layout(local_size_x_id = 2) in;
layout(constant_id = 0) const uint K = 4096;
layout(constant_id = 1) const uint LB = 12;
// invocations: P / 16, to a multiple of 32
layout(constant_id = 2) const uint NL = 256;
// elements in shared memory at once: K or a part of it, blocks of the transform
layout(constant_id = 3) const uint P = 4096;
layout(constant_id = 4) const float F = 1.0;
#ifdef GATE
layout(constant_id = 5) const float B = 1.0;
#endif
#if defined(LN)
layout(push_constant) uniform Pc { F1 x; F1 s; U4 o; F1 ts; H1 y; F1 g; float eps; };
#elif defined(RMS)
layout(push_constant) uniform Pc { F1 x; F1 s; U4 o; F1 ts; H1 y; F1 g; F1 w; float eps; };
#else
layout(push_constant) uniform Pc { H1 x; U4 o; F1 ts; };
#endif
const uint SG = NL / 32u, T = P / 16u;
shared float sh[P];
shared float part[SG];

// the transform of 16 elements along the first bits of their index below `to`, not scaled
void had16(inout float v[16], const uint to) {
    [[unroll]] for (uint h = 1u; h < to; h *= 2u) {
        [[unroll]] for (uint i = 0u; i < 16u; i++) {
            if ((i & h) == 0u) {
                float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
}

// element m of the 16 that lane `l` transforms along the index bits from `b` on
uint at(uint l, uint m, const uint b) { return ((l >> b) << (b + 4u)) | (m << b) | (l & ((1u << b) - 1u)); }

float sum_all(float a) {
    a = subgroupAdd(a);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = a; }
    barrier();
    a = 0.0;
    [[unroll]] for (uint g = 0u; g < SG; g++) { a += part[g]; }
    barrier();
    return a;
}

void main() {
    uint l = LANE, t = gl_WorkGroupID.y;
    // (constant where the lanes are as many as the parts of 16)
    bool on = T == NL || l < T;
    // the row's elements P b + 16 l + m, the largest one
    float r[K / P * 16u], top = 0.0;
    [[unroll]] for (uint b = 0u; b < K / P; b++) {
        float v[16];
        uint row = t * K + b * P;
#ifdef GLU
        row += t * K;
#endif
        [[unroll]] for (uint m = 0u; m < 16u; m++) { v[m] = 0.0; }
        if (on) {
            [[unroll]] for (uint m = 0u; m < 16u; m++) {
                uint e = row + at(l, m, LB - 4u);
#ifdef GLU
                float a = float(x.v[e]);
                v[m] = a / (1.0 + exp(-a)) * float(x.v[e + K]);
#else
                v[m] = float(x.v[e]);
#endif
#ifdef GATE
                v[m] += g.v[e - row] * (float(y.v[e]) * B);
                x.v[e] = v[m];
#endif
            }
        }
#ifdef LN
        float a = 0.0;
        [[unroll]] for (uint m = 0u; m < 16u; m++) { a += v[m]; }
        a = sum_all(a) / float(K);
        [[unroll]] for (uint m = 0u; m < 16u; m++) { v[m] -= a; }
#endif
#if defined(LN) || defined(RMS)
        float q = 0.0;
        [[unroll]] for (uint m = 0u; m < 16u; m++) { q += v[m] * v[m]; }
        q = inversesqrt(sum_all(q) / float(K) + eps);
        if (on) {
            [[unroll]] for (uint m = 0u; m < 16u; m++) {
                uint e = at(l, m, LB - 4u);
#ifdef LN
                v[m] *= q * (1.0 + s.v[e]);
#else
                v[m] = v[m] * q * w.v[e] * (1.0 + s.v[K + e]) + s.v[e];
#endif
            }
        }
#endif
        had16(v, 16u);
        if (on) { [[unroll]] for (uint m = 0u; m < 16u; m++) { sh[at(l, m, LB - 4u)] = v[m]; } }
        barrier();
        if (LB > 8u) {
            if (on) {
                [[unroll]] for (uint m = 0u; m < 16u; m++) { v[m] = sh[at(l, m, 4u)]; }
                had16(v, 1u << (LB - 8u));
                [[unroll]] for (uint m = 0u; m < 16u; m++) { sh[at(l, m, 4u)] = v[m]; }
            }
            barrier();
        }
        if (on) { [[unroll]] for (uint m = 0u; m < 16u; m++) { v[m] = sh[l * 16u + m]; } }
        had16(v, 16u);
        [[unroll]] for (uint m = 0u; m < 16u; m++) {
            r[b * 16u + m] = on ? v[m] / float(1u << (LB / 2u)) : 0.0;
            top = max(top, abs(r[b * 16u + m]));
        }
        if (K > P) { barrier(); }
    }
    top = subgroupMax(top);
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = top; }
    barrier();
    [[unroll]] for (uint g = 0u; g < SG; g++) { top = max(top, part[g]); }
    // (a row of zeros)
    top = max(top, 1e-20);
    if (l == 0u) { ts.v[t] = top / 127.0 * F; }
    float f = 127.0 / top;
    if (!on) { return; }
    [[unroll]] for (uint b = 0u; b < K / P; b++) {
        uvec4 w;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            const uint i = b * 16u + j * 4u;
            w[j] = pack32(i8vec4(round(vec4(r[i], r[i + 1u], r[i + 2u], r[i + 3u]) * f)));
        }
        o.v[(t * K + b * P) / 16u + l] = w;
    }
}
