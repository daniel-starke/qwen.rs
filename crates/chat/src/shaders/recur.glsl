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
// With -DWALK the rows are a tree's or those of a path in it, in the order of `walk` (`walk.glsl`), whatever `n` says.
// Grid: x = 32 HV.
layout(local_size_x = 32) in;
#ifdef WALK
#include "walk.glsl"
// places for kept states: with 3 of them a call of 8 takes 5 % longer than with one
layout(constant_id = 0) const uint PLACES = 3;
#define ORDER Walk walk;
#else
#define ORDER
#endif
#ifdef RATES
layout(push_constant) uniform Pc { V4 st; V4 x; V2 bg; V4 o; V4 keep; uint n; uint back; F1 a; F1 b; F1 bias; F1 coef; ORDER };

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
layout(push_constant) uniform Pc { V4 st; V4 x; V2 bg; V4 o; V4 keep; uint n; uint back; ORDER };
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
#ifdef WALK
    // (the first row is always the call's)
    uint count = walk.n, next = 0u;
    // the states that several rows follow (in shared memory they would slow down the steps around this one)
    vec4 aside[PLACES][4];
    uvec4 steps = steps_of(walk);
#else
    uint count = n;
#endif
    for (uint i1 = 0u; i1 < count; i1++) {
        vec4 k = k1, q = q1, v = v1;
        vec2 b = b1;
#ifdef WALK
        uint own = i1 == 0u ? step_of(steps, 0u) : next, t = own & 15u, from = (own >> 4u) & 3u, to = own >> 6u;
        next = step_of(steps, min(i1 + 1u, count - 1u));
        uint t1 = next & 15u, at = t1 * QKV4;
        if (from > 0u) {
            [[unroll]] for (uint p = 0u; p < PLACES; p++) {
                if (from == p + 1u) {
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { s[i] = aside[p][i]; }
                }
            }
        }
#else
        uint t = i1, t1 = min(t + 1u, count - 1u), at = t1 * QKV4;
#endif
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
#ifdef WALK
        if (to > 0u) {
            [[unroll]] for (uint p = 0u; p < PLACES; p++) {
                if (to == p + 1u) {
                    [[unroll]] for (uint i = 0u; i < 4u; i++) { aside[p][i] = s[i]; }
                }
            }
        }
#endif
    }
    [[unroll]] for (uint i = 0u; i < 4u; i++) { st.v[(4u * c + i) * 32u + l] = s[i]; }
}
