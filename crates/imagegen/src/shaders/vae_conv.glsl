#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#include "../../../chat/src/shaders/common.glsl"
// A VAE convolution as one GEMM over gathered taps: `x` [ih][iw][ci] f32 to
// `y` [oh][ow][co] f32, weights `w` [co][kp] f16 with column k = tap ci + c
// (zero past kk kk ci), bias `b` [co]. Input pixel of output (oy, ox) and tap
// (dy, dx): (oy st + dy - pad, ox st + dx - pad) in the input upsampled 2x
// nearest when `up`, zero outside it. flags & 3: 1 = x * inv[pixel] * g[c]
// (the RMS norm of `vae_norm.glsl`), 2 = the same then SiLU, 3 = x * g[c] + inv[c]
// then SiLU (a group norm's per-channel scale and shift); flags & 4: the
// output clamped to [-1, 1]; flags & 8: `add` [oh][ow][co] is
// added; flags & 16: reflect padding instead of zeros. Inputs are rounded to f16,
// products summed in f32.
// Grid: x = output pixels / 64, y = output channels / 64.
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc {
    F1 x; H1 w; F1 b; F1 inv; F1 g; F1 add; F1 y;
    uint ci; uint co; uint kp; uint kk; uint st; uint pad; uint up;
    uint ih; uint iw; uint oh; uint ow; uint flags;
};

#define RM gl_CooperativeMatrixLayoutRowMajor
#define CM gl_CooperativeMatrixLayoutColumnMajor
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define AM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define BM coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

shared float16_t as_[64u * 32u];
shared float16_t bs[64u * 32u];
shared float cs[64u * 64u];

void main() {
    uint t = LANE, sg = gl_SubgroupID;
    uint m0 = gl_WorkGroupID.x * 64u, n0 = gl_WorkGroupID.y * 64u;
    uint np = oh * ow, kt = kk * kk * ci, lh = ih << up, lw = iw << up;
    uint col = t & 31u;
    // this invocation's 16 rows of the A tile: m = t / 32 + 4 i
    ivec2 pix[16];
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint m = m0 + (t >> 5u) + 4u * i;
        pix[i] = m < np ? ivec2(int(m / ow) * int(st) - int(pad), int(m % ow) * int(st) - int(pad)) : ivec2(-100000);
    }
    ACC acc[4];
    [[unroll]] for (uint j = 0u; j < 4u; j++) { acc[j] = ACC(0.0); }
    uint mode = flags & 3u;
    for (uint k0 = 0u; k0 < kp; k0 += 32u) {
        uint k = k0 + col;
        uint tap = k / ci, c = k % ci;
        int dy = int(tap / kk), dx = int(tap % kk);
        float gc = mode != 0u && k < kt ? g.v[c] : 0.0;
        float bc = mode == 3u && k < kt ? inv.v[c] : 0.0;
        bool refl = (flags & 16u) != 0u;
        [[unroll]] for (uint i = 0u; i < 16u; i++) {
            int yy = pix[i].x + dy, xx = pix[i].y + dx;
            if (refl && pix[i].x > -100000) {
                yy = yy < 0 ? -yy : yy >= int(lh) ? 2 * (int(lh) - 1) - yy : yy;
                xx = xx < 0 ? -xx : xx >= int(lw) ? 2 * (int(lw) - 1) - xx : xx;
            }
            float v = 0.0;
            if (k < kt && yy >= 0 && xx >= 0 && yy < int(lh) && xx < int(lw)) {
                uint p = (uint(yy) >> up) * iw + (uint(xx) >> up);
                v = x.v[p * ci + c];
                if (mode == 3u) {
                    v = v * gc + bc;
                    v = v / (1.0 + exp(-v));
                } else if (mode != 0u) {
                    v *= inv.v[p] * gc;
                    if (mode == 2u) { v = v / (1.0 + exp(-v)); }
                }
            }
            as_[((t >> 5u) + 4u * i) * 32u + col] = float16_t(v);
        }
        [[unroll]] for (uint i = 0u; i < 16u; i++) {
            uint n = (t >> 5u) + 4u * i;
            bs[n * 32u + col] = n0 + n < co ? w.v[(n0 + n) * kp + k] : float16_t(0.0);
        }
        barrier();
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            AM a;
            coopMatLoad(a, as_, sg * 16u * 32u + h * 16u, 32u, RM);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                BM bm;
                coopMatLoad(bm, bs, j * 16u * 32u + h * 16u, 32u, CM);
                acc[j] = coopMatMulAdd(a, bm, acc[j]);
            }
        }
        barrier();
    }
    [[unroll]] for (uint j = 0u; j < 4u; j++) { coopMatStore(acc[j], cs, sg * 16u * 64u + j * 16u, 64u, RM); }
    barrier();
    for (uint e = t; e < 64u * 64u; e += 128u) {
        uint m = m0 + (e >> 6u), n = n0 + (e & 63u);
        if (m >= np || n >= co) { continue; }
        float v = cs[e] + b.v[n];
        if ((flags & 8u) != 0u) { v += add.v[m * co + n]; }
        if ((flags & 4u) != 0u) { v = clamp(v, -1.0, 1.0); }
        y.v[m * co + n] = v;
    }
}
