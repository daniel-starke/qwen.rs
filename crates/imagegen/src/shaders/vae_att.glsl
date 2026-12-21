#version 450
#include "../../../chat/src/shaders/common.glsl"
// The VAE's mid-block attention, one head of all `c` channels over the `n`
// pixels: `qkv` [n][3c] f32 (q, k, v) to `o` [n][c] f32, f32 throughout. A
// workgroup takes QB queries; its invocations take a key each per chunk of
// 256 (scores, online softmax) and the channels t + 256 j for the values.
// c <= 256 CJ. Grid: x = n / QB.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint QB = 4;
layout(push_constant) uniform Pc { F1 qkv; F1 o; uint n; uint c; };

#define CJ 6u
shared float qs[QB * 1536u];
shared float sc[QB * 256u];
shared float part[QB * 8u];

void main() {
    uint t = LANE, q0 = gl_WorkGroupID.x * QB, c3 = 3u * c;
    float scale = inversesqrt(float(c));
    for (uint e = t; e < QB * c; e += 256u) {
        uint q = q0 + e / c;
        qs[e] = q < n ? qkv.v[q * c3 + e % c] * scale : 0.0;
    }
    float acc[QB * CJ], m[QB], l[QB];
    [[unroll]] for (uint q = 0u; q < QB; q++) {
        m[q] = -1e30; l[q] = 0.0;
        [[unroll]] for (uint j = 0u; j < CJ; j++) { acc[q * CJ + j] = 0.0; }
    }
    barrier();
    for (uint j0 = 0u; j0 < n; j0 += 256u) {
        uint key = j0 + t;
        float s[QB];
        [[unroll]] for (uint q = 0u; q < QB; q++) { s[q] = -1e30; }
        if (key < n) {
            [[unroll]] for (uint q = 0u; q < QB; q++) { s[q] = 0.0; }
            for (uint d = 0u; d < c; d++) {
                float kv = qkv.v[key * c3 + c + d];
                [[unroll]] for (uint q = 0u; q < QB; q++) { s[q] = fma(qs[q * c + d], kv, s[q]); }
            }
        }
        [[unroll]] for (uint q = 0u; q < QB; q++) {
            float mx = subgroupMax(s[q]);
            if (gl_SubgroupInvocationID == 0u) { part[q * 8u + gl_SubgroupID] = mx; }
        }
        barrier();
        float mn[QB], f[QB];
        [[unroll]] for (uint q = 0u; q < QB; q++) {
            float mx = m[q];
            [[unroll]] for (uint g = 0u; g < 8u; g++) { mx = max(mx, part[q * 8u + g]); }
            mn[q] = mx;
            f[q] = exp(m[q] - mx);
            float p = key < n ? exp(s[q] - mx) : 0.0;
            sc[q * 256u + t] = p;
            s[q] = p;
        }
        barrier();
        [[unroll]] for (uint q = 0u; q < QB; q++) {
            float sm = subgroupAdd(s[q]);
            if (gl_SubgroupInvocationID == 0u) { part[q * 8u + gl_SubgroupID] = sm; }
        }
        barrier();
        uint nk = min(256u, n - j0);
        [[unroll]] for (uint q = 0u; q < QB; q++) {
            float sm = 0.0;
            [[unroll]] for (uint g = 0u; g < 8u; g++) { sm += part[q * 8u + g]; }
            l[q] = l[q] * f[q] + sm;
            m[q] = mn[q];
            [[unroll]] for (uint j = 0u; j < CJ; j++) { acc[q * CJ + j] *= f[q]; }
        }
        [[unroll]] for (uint j = 0u; j < CJ; j++) {
            uint ch = t + 256u * j;
            if (ch >= c) { continue; }
            for (uint r = 0u; r < nk; r++) {
                float vv = qkv.v[(j0 + r) * c3 + 2u * c + ch];
                [[unroll]] for (uint q = 0u; q < QB; q++) { acc[q * CJ + j] = fma(sc[q * 256u + r], vv, acc[q * CJ + j]); }
            }
        }
        barrier();
    }
    [[unroll]] for (uint q = 0u; q < QB; q++) {
        if (q0 + q >= n) { continue; }
        [[unroll]] for (uint j = 0u; j < CJ; j++) {
            uint ch = t + 256u * j;
            if (ch < c) { o.v[(q0 + q) * c + ch] = acc[q * CJ + j] / l[q]; }
        }
    }
}
