#version 450
#include "../../../chat/src/shaders/common.glsl"
// The partials of a sound, from spectra `s` [T][2048] vec4 of 4096 samples, 480 apart (`nf_spec`): peaks
// that stand over what lies 35 to 80 Hz beside them. Noise that comes again every 40 ms has lines too,
// 25 Hz apart, whose phase stands still from row to row of the latent, 4 frames; such a line has to stand
// out more. Three passes: `a` = power over 5 frames and how still the phase stands, `b` = what is a peak,
// `o` = the peaks' spectra, WIDE bins to either side of each.
// Grid: 2048 / 256, T.
layout(constant_id = 0) const uint PASS = 0;
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { V4 s; V2 a; F1 b; V4 o; uint T; float over; float still; };
#define K 2048
#define WIDE 4
// under this bin nothing is a partial that the filter has to spare
#define FIRST 230

float ramp(float v, float lo, float hi) { return clamp((v - lo) / (hi - lo), 0.0, 1.0); }

void power(int t, int k) {
    float p = 0.0, n = 0.0;
    vec2 d = vec2(0.0);
    [[unroll]] for (int u = max(t - 4, 0); u <= min(t + 4, int(T) - 1); u++) {
        vec4 x = s.v[u * K + k];
        if (abs(u - t) <= 2) {
            p += 0.5 * dot(x, x) + 1e-14;
            n += 1.0;
        }
        if (u <= t && u + 4 < int(T)) {
            vec4 y = s.v[(u + 4) * K + k];
            d += vec2(dot(x, y), dot(y.yw, x.xz) - dot(y.xz, x.yw));
        }
    }
    a.v[t * K + k] = vec2(p / n, d.x / (length(d) + 1e-14));
}

void peak(int t, int k) {
    vec2 x = a.v[t * K + k], beside = vec2(0.0);
    bool top = true;
    [[unroll]] for (int e = 1; e <= 7; e++) {
        vec2 q = vec2(a.v[t * K + max(k - e, 0)].x, a.v[t * K + min(k + e, K - 1)].x);
        if (e <= 2) { top = top && all(greaterThanEqual(vec2(x.x), q)); } else { beside += 0.2 * q; }
    }
    float near = 0.5 * min(beside.x, beside.y) + 0.25 * (beside.x + beside.y);
    float f = mix(over, still, ramp(x.y, 0.3, 0.7));
    b.v[t * K + k] = top ? ramp(x.x / near, 0.6 * f, f) : 0.0;
}

void main() {
    int t = int(gl_WorkGroupID.y), k = int(gl_GlobalInvocationID.x);
    if (PASS == 0u) {
        power(t, k);
    } else if (PASS == 1u) {
        peak(t, k);
    } else {
        float m = 0.0;
        [[unroll]] for (int e = -WIDE; e <= WIDE; e++) { m = max(m, b.v[t * K + clamp(k + e, 0, K - 1)]); }
        o.v[t * K + k] = k > FIRST ? s.v[t * K + k] * m : vec4(0.0);
    }
}
