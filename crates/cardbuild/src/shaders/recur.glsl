#version 450
#include "common.glsl"
// The gated delta-net recurrence over n positions from a zero state, per value head h with key
// head h / (H / 16):
//   st *= g;  a = st^T k;  d = (v - a) beta;  st += k (x) d;  o = st^T q
// with g = exp(coef softplus(pa + bias)), beta = sigmoid(pb). A column of a head's state
// only mixes with itself, so a subgroup keeps 4 columns in registers over all
// positions, a lane 4 rows of each.
//   x [n][32 + H][128] (`conv.glsl`), pa, pb [n][H], bias, coef [H], o [n][H][128]
// Grid: 32 H.
layout(local_size_x = 32) in;
layout(constant_id = 0) const uint H = 32;
layout(push_constant) uniform Pc { V4 x; F1 pa; F1 pb; F1 bias; F1 coef; V4 o; uint n; };

void main() {
    uint l = gl_SubgroupInvocationID, c = GROUP, h = c / 32u, j = c % 32u;
    vec4 s[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) { s[i] = vec4(0.0); }
    uint qa = h / (H / 16u) * 32u + l, ka = qa + 512u, va = 1024u + h * 32u + j;
    float db = bias.v[h], ac = coef.v[h];
    for (uint t = 0u; t < n; t++) {
        uint at = t * (32u + H) * 32u;
        vec4 q = x.v[at + qa], k = x.v[at + ka], v = x.v[at + va];
        float p = pa.v[t * H + h] + db;
        float g = exp(ac * (p > 20.0 ? p : log(1.0 + exp(p)))), beta = sigmoid(pb.v[t * H + h]);
        vec4 a, r;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            s[i] *= g;
            a[i] = dot(s[i], k);
        }
        vec4 d = (v - subgroupAdd(a)) * beta;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            s[i] += k * d[i];
            r[i] = dot(s[i], q);
        }
        r = subgroupAdd(r);
        if (l == 0u) { o.v[(t * H + h) * 32u + j] = r; }
    }
}
