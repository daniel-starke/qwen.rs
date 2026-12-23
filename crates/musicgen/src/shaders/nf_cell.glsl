#version 450
#include "../../../chat/src/shaders/common.glsl"
// What the noise filter does to a sound's spectra `x` [T][512] vec4 of 1024 samples, 192 apart (`nf_spec`):
// ten frames are a row of the latent, after one, two or three of which the decoder's noise comes again.
// Where a stretch of the spectrum does that and is no partial and no attack, noise of the same power and
// covariance of the channels takes its place, made of the spectra `w` of independent noise. The passes:
//   0  `p`: the power
//   1  `u`: the bins over the power around them, at most 2; `e`: the power of 33 bins
//   2  `c`: over 5 frames of `u` the power and the products with those 1, 2, 3 rows before
//   3  `d`: `c` over 65 bins
//   4  `g`: how much is to be exchanged by likeness and shape, and whether an attack begins
//   5  `y`: the spectra's change
// Grid: 2, T.
layout(constant_id = 0) const uint PASS = 0;
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 x; V4 w; F1 p; V4 u; F1 e; V4 c; V4 d; V2 g; V4 y; uint T; float lo; float hi; };
#define K 512
#define N 1024
#define ROW 10
#define AT(t, k) ((t) * K + (k))

float ramp(float v, float a, float b) { return clamp((v - a) / (b - a), 0.0, 1.0); }

void whiten(int t, int k) {
    float s = 0.0, n = 0.0, m = 0.0, l = 0.0;
    for (int j = max(k - 16, 0); j <= min(k + 16, K - 1); j++) {
        m += p.v[AT(t, j)];
        l += 1.0;
        if (abs(j - k) > 8) { continue; }
        for (int f = max(t - 1, 0); f <= min(t + 1, int(T) - 1); f++) {
            s += p.v[AT(f, j)];
            n += 1.0;
        }
    }
    e.v[AT(t, k)] = m / l;
    vec4 v = x.v[AT(t, k)] / sqrt(s / n + 1e-12);
    vec2 a = max(0.5 * vec2(length(v.xy), length(v.zw)), 1.0);
    u.v[AT(t, k)] = v / a.xxyy;
}

void products(int t, int k) {
    vec4 s = vec4(0.0), n = vec4(1e-9);
    for (int f = max(t - 2, 0); f <= min(t + 2, int(T) - 1); f++) {
        vec4 v = u.v[AT(f, k)];
        [[unroll]] for (int r = 0; r < 4; r++) {
            int b = f - r * ROW;
            if (b < 0) { continue; }
            s[r] += 0.5 * dot(v, u.v[AT(b, k)]);
            n[r] += 1.0;
        }
    }
    c.v[AT(t, k)] = s / n;
}

void around(int t, int k) {
    vec4 s = vec4(0.0);
    float n = 0.0;
    for (int j = max(k - 32, 0); j <= min(k + 32, K - 1); j++) {
        s += c.v[AT(t, j)];
        n += 1.0;
    }
    d.v[AT(t, k)] = s / n;
}

float over_frames(int t, int k) {
    float s = 0.0, n = 0.0;
    for (int f = max(t - 3, 0); f <= min(t + 3, int(T) - 1); f++) {
        s += p.v[AT(f, k)];
        n += 1.0;
    }
    return s / n;
}

void judge(int t, int k) {
    vec4 now = d.v[AT(t, k)];
    float again = 0.0;
    [[unroll]] for (int r = 1; r <= 3; r++) {
        int b = t - r * ROW, f = t + r * ROW;
        if (b >= 0) { again = max(again, now[r] / sqrt(now.x * d.v[AT(b, k)].x + 1e-20)); }
        if (f < int(T)) {
            vec4 v = d.v[AT(f, k)];
            again = max(again, v[r] / sqrt(now.x * v.x + 1e-20));
        }
    }
    float near = 0.0, n = 0.0;
    for (int j = max(k - 10, 0); j <= min(k + 10, K - 1); j++) {
        near += over_frames(t, j);
        n += 1.0;
    }
    float partial = over_frames(t, k) / (near / n + 1e-20);
    float usual = 0.0;
    n = 0.0;
    for (int f = max(t - 10, 0); f <= min(t + 10, int(T) - 1); f++) {
        usual += e.v[AT(f, k)];
        n += 1.0;
    }
    float attack = e.v[AT(t, k)] / (min(usual / n, 2.0 * e.v[AT(max(t - 6, 0), k)]) + 1e-14);
    float hz = float(k) * 48000.0 / float(N);
    float m = ramp(again, lo, hi) * (1.0 - ramp(partial, 3.0, 6.0));
    m *= ramp(hz, 3000.0, 5000.0) * (1.0 - ramp(hz, 18000.0, 20000.0));
    g.v[AT(t, k)] = vec2(m, ramp(attack, 1.8, 3.0));
}

void exchange(int t, int k) {
    float m = 0.0, n = 0.0, keep = 0.0;
    vec2 q = vec2(0.0), r = vec2(0.0);
    for (int f = max(t - 3, 0); f <= min(t + 3, int(T) - 1); f++) {
        keep = max(keep, g.v[AT(f, k)].y);
        if (abs(f - t) > 1) { continue; }
        for (int j = max(k - 4, 0); j <= min(k + 4, K - 1); j++) {
            vec4 v = x.v[AT(f, j)];
            m += g.v[AT(f, j)].x;
            q += vec2(dot(v.xy, v.xy), dot(v.zw, v.zw));
            // right times the left's conjugate
            r += vec2(dot(v.xy, v.zw), v.w * v.x - v.z * v.y);
            n += 1.0;
        }
    }
    m = m / n * (1.0 - keep);
    if (m <= 0.0) {
        y.v[AT(t, k)] = vec4(0.0);
        return;
    }
    q = q / n + 1e-14;
    // the covariance's Cholesky factor times independent noise of power 1
    vec4 v = w.v[AT(t, k)] / sqrt(0.375 * float(N));
    float a = sqrt(q.x), h;
    vec2 b = r / (n * a);
    h = sqrt(max(q.y - dot(b, b), 0.0));
    vec4 fresh = vec4(a * v.xy, vec2(b.x * v.x - b.y * v.y, b.x * v.y + b.y * v.x) + h * v.zw);
    y.v[AT(t, k)] = (sqrt(1.0 - m) - 1.0) * x.v[AT(t, k)] + sqrt(m) * fresh;
}

void main() {
    int t = int(gl_WorkGroupID.y), k = int(gl_GlobalInvocationID.x);
    switch (PASS) {
    case 0u: p.v[AT(t, k)] = 0.5 * dot(x.v[AT(t, k)], x.v[AT(t, k)]); break;
    case 1u: whiten(t, k); break;
    case 2u: products(t, k); break;
    case 3u: around(t, k); break;
    case 4u: judge(t, k); break;
    default: exchange(t, k);
    }
}
