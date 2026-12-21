#version 450
#include "common.glsl"
#include "dims.glsl"
// The n-gram embedding's gate and norm, per stream: its key (`key`
// [n][4][2048]) against the stream, the gate g [n][4], and the gated value
// (`val` [n][2048]) normalized, `o` [n][4][2048].
// Grid: x = streams, y = positions.
layout(local_size_x_id = 16) in;
layout(push_constant) uniform Pc { V4 x; V4 key; V4 val; V4 nk; V4 nq; V4 nc; F1 g; V4 o; };
shared vec4 ss[W4 / 32u];

void main() {
    uint t = gl_WorkGroupID.y, c = gl_WorkGroupID.x, i = LANE;
    uint at = (t * HC + c) * W4 + i, e = c * W4 + i;
    vec4 a = key.v[at], b = x.v[at], v = val.v[t * W4 + i];
    ss[gl_SubgroupID] = subgroupAdd(vec4(dot(a, a), dot(b, b), dot(v, v), dot(a * nk.v[e], b * nq.v[e])));
    barrier();
    vec4 s = vec4(0.0);
    [[unroll]] for (uint j = 0u; j < W4 / 32u; j++) { s += ss[j]; }
    s.xyz /= float(W);
    float d = s.w * inversesqrt(s.x + EPS) * inversesqrt(s.y + EPS) / sqrt(float(W));
    d = sqrt(max(abs(d), 1e-6)) * (d < 0.0 ? -1.0 : 1.0);
    d = 1.0 / (1.0 + exp(-d));
    if (i == 0u) { g.v[t * HC + c] = d; }
    o.v[at] = v * nc.v[e] * (d * inversesqrt(d * d * s.z + EPS));
}
