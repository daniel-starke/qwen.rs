#version 450
#include "common.glsl"
#include "dims.glsl"
// The gated delta-net recurrence over n positions, per value head h with
// key head h / (HV / 16):
//   st *= g;  a = st^T k;  d = (v - a) beta;  st += k (x) d;  o = st^T q
// A column of a head's state only mixes with itself, so a subgroup keeps 4
// columns in registers over all positions, a lane 4 rows of each. The next
// position's inputs load while this one computes.
//   st [32][128 columns][128 rows], x [n][64][128] (`conv.glsl`'s heads),
//   bg [n][32] (beta, g), o [n][32][128]
// With `keep`, the state before goes there, so that the sequence can go back;
// with `back` too, the positions start from `keep` instead, and `o` is not
// written (a call's first n positions again, after it was taken back).
// With -DRATES the rates come from the two small projections `a` and `b` as `rate.glsl` makes them, and
// go to `bg` if there is one: a step less for a call of a few positions.
// Grid: x = 32 HV.
layout(local_size_x = 32) in;
#ifdef RATES
layout(push_constant) uniform Pc { V4 st; V4 x; V2 bg; V4 o; V4 keep; uint n; uint back; F1 a; F1 b; F1 bias; F1 coef; };

vec2 rates(uint t, uint h) {
    float x = a.v[t * HV + h] + bias.v[h];
    // ln(1 + e^x), whose small values log() loses
    float e = exp(min(x, 20.0));
    float s = x > 20.0 ? x : x < -5.0 ? e * (1.0 - e * (0.5 - e / 3.0)) : log(1.0 + e);
    vec2 r = vec2(1.0 / (1.0 + exp(-b.v[t * HV + h])), exp(coef.v[h] * s));
    if (uvec2(bg) != uvec2(0u) && LANE == 0u && gl_WorkGroupID.x % 32u == 0u) { bg.v[t * HV + h] = r; }
    return r;
}
#else
layout(push_constant) uniform Pc { V4 st; V4 x; V2 bg; V4 o; V4 keep; uint n; uint back; };
#endif

void main() {
    uint l = gl_SubgroupInvocationID, c = gl_WorkGroupID.x, h = c / 32u, j = c % 32u;
    vec4 s[4];
    bool kept = uvec2(keep) != uvec2(0u);
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint at = (4u * c + i) * 32u + l;
        s[i] = back != 0u ? keep.v[at] : st.v[at];
        if (kept && back == 0u) { keep.v[at] = s[i]; }
    }
    uint qa = h / (HV / 16u) * 32u + l, ka = qa + 512u, va = 1024u + h * 32u + j;
    vec4 q1 = x.v[qa], k1 = x.v[ka], v1 = x.v[va];
#ifdef RATES
    vec2 b1 = rates(0u, h);
#else
    vec2 b1 = bg.v[h];
#endif
    for (uint t = 0u; t < n; t++) {
        vec4 k = k1, q = q1, v = v1;
        vec2 b = b1;
        uint t1 = min(t + 1u, n - 1u), at = t1 * QKV4;
        q1 = x.v[at + qa];
        k1 = x.v[at + ka];
        v1 = x.v[at + va];
#ifdef RATES
        b1 = rates(t1, h);
#else
        b1 = bg.v[t1 * HV + h];
#endif
        vec4 a, r;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            s[i] *= b.y;
            a[i] = dot(s[i], k);
        }
        vec4 d = (v - subgroupAdd(a)) * b.x;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            s[i] += k * d[i];
            r[i] = dot(s[i], q);
        }
        r = subgroupAdd(r);
        if (l == 0u && back == 0u) { o.v[(t * HV + h) * 32u + j] = r; }
    }
    [[unroll]] for (uint i = 0u; i < 4u; i++) { st.v[(4u * c + i) * 32u + l] = s[i]; }
}
