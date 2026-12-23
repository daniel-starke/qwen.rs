#version 450
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
#include "../../../chat/src/shaders/common.glsl"
// `dit_qkv.glsl` for grouped heads and rotate-half: `y` [n][(QH + 2 KH) HD] f32 (f16 with HY,
// and with I8 int8 rows as there, their transform's scales behind them) has the queries
// of QH heads of HD (up to 128), then the keys and the values of KH, to row `kr + t` of `q`
// [QH][qs][128] and of `k`, `v` [KH][ks][128], f16, channels from HD on 0. Channels d and d + HALF
// (d < HALF) are a rotary pair at angle d of `cs` [pos][2][64] (cosines, sines); channels from
// 2 HALF on pass. Padding as there.
// Grid: x = QH, y = rows (a multiple of 16).
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint QH = 32;
layout(constant_id = 1) const uint KH = 8;
layout(constant_id = 2) const uint HALF = 64;
layout(constant_id = 3) const uint HD = 128;
#ifdef HY
#define Y H1
#else
#define Y F1
#endif
#ifdef I8
#define Q U1
#else
#define Q H1
#endif
layout(push_constant) uniform Pc { Y y; F1 nw; F1 cs; Q q; Q k; H1 v; uint n; uint qs; uint ks; uint kr; uint p0; float eps; };
shared vec2 part[4];
const uint W = (QH + 2u * KH) * HD;
#ifdef I8
#include "rows8.glsl"
#endif

void main() {
    uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, d = LANE;
    bool kv = h < KH, on = t < n && d < HD;
    uint qr = h * qs + kr + t, kw = h * ks + kr + t;
    bool turn = d < 2u * HALF;
    uint at = t * W + h * HD, o = !turn ? d : d < HALF ? d + HALF : d - HALF;
    float a = 0.0, a2 = 0.0, b = 0.0, b2 = 0.0, val = 0.0;
    if (on) {
        a = float(y.v[at + d]);
        a2 = float(y.v[at + o]);
        if (kv) {
            b = float(y.v[at + QH * HD + d]);
            b2 = float(y.v[at + QH * HD + o]);
            val = float(y.v[at + (QH + KH) * HD + d]);
        }
    }
    vec2 e = subgroupAdd(vec2(a * a, b * b));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = e; }
    barrier();
    vec2 r = inversesqrt((part[0] + part[1] + part[2] + part[3]) / float(HD) + eps);
    a *= r.x * nw.v[d];
    a2 *= r.x * nw.v[o];
    b *= r.y * nw.v[128u + d];
    b2 *= r.y * nw.v[128u + o];
    uint p = (p0 + t) * 128u + (d < HALF ? d : d - HALF);
    float c = on && turn ? cs.v[p] : on ? 1.0 : 0.0, si = on && turn ? cs.v[p + 64u] : 0.0;
    if (d < HALF) { si = -si; }
    vec2 row = vec2((a * c + a2 * si) * (HD == 128u ? 0.08838834764831845 : HD == 64u ? 0.125 : inversesqrt(float(HD))), b * c + b2 * si);
    if (kv) { v.v[kw * 128u + d] = float16_t(val); }
#ifdef I8
    uvec2 w = rows8(row);
    if ((d & 3u) == 0u) {
        q.v[qr * 32u + d / 4u] = w.x;
        if (kv) { k.v[kw * 32u + d / 4u] = w.y; }
    }
    if (d == 0u) {
        q.v[QH * qs * 32u + qr] = floatBitsToUint(row.x);
        if (kv) { k.v[KH * ks * 32u + kw] = floatBitsToUint(row.y); }
    }
#else
    q.v[qr * 128u + d] = float16_t(row.x);
    if (kv) { k.v[kw * 128u + d] = float16_t(row.y); }
#endif
}
