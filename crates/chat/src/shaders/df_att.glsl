#version 450
#include "common.glsl"
// The DFlash2 drafter's attention on `df_heads.glsl`'s rows: a block of N queries, 8 or as defined, at positions from
// `pos` on sees the last WIN positions up to its own and the whole block, whose keys and values are in
// the rings too. `o` [N][HQ][128] f32. A workgroup takes one query of the 4 heads that share a key
// head, a subgroup every 8th key, AHEAD of which are loaded at a time: one by one each would be waited for.
// Grid: x = HK, y = N.
layout(local_size_x = 256) in;
layout(constant_id = 1) const uint HK = 8;
layout(constant_id = 2) const uint RING = 2304;
#ifndef N
#define N 8u
#endif
const uint WIN = 2048u, G = 4u, MOST = WIN + N, AHEAD = 8u;
layout(push_constant) uniform Pc { H4 q; H4 k; H4 v; V4 o; U1 pos; };
// a key's score for each head; then the subgroups' sums
shared vec4 sm[MOST];
shared vec4 red[8];

void main() {
    uint y = gl_WorkGroupID.y, kh = gl_WorkGroupID.x, l = gl_SubgroupInvocationID, sg = gl_SubgroupID;
    uint p = pos.v[0], first = min(max(p + y + 1u, WIN) - WIN, p), n = p + N - first;
    vec4 a[G];
    [[unroll]] for (uint h = 0u; h < G; h++) { a[h] = vec4(q.v[((y * HK + kh) * G + h) * 32u + l]); }
    vec4 m = vec4(-1e30), z = vec4(0.0);
    for (uint j0 = sg; j0 < n; j0 += 8u * AHEAD) {
        f16vec4 c[AHEAD];
        [[unroll]] for (uint e = 0u; e < AHEAD; e++) { c[e] = k.v[(kh * RING + (first + min(j0 + 8u * e, n - 1u)) % RING) * 32u + l]; }
        [[unroll]] for (uint e = 0u; e < AHEAD; e++) {
            uint j = j0 + 8u * e;
            vec4 b = vec4(c[e]), s;
            [[unroll]] for (uint h = 0u; h < G; h++) { s[h] = dot(a[h], b); }
            s = subgroupAdd(s);
            if (j < n) {
                m = max(m, s);
                if (l == 0u) { sm[j] = s; }
            }
        }
    }
    if (l == 0u) { red[sg] = m; }
    barrier();
    [[unroll]] for (uint j = 0u; j < 8u; j++) { m = max(m, red[j]); }
    [[unroll]] for (uint h = 0u; h < G; h++) { a[h] = vec4(0.0); }
    for (uint j0 = sg; j0 < n; j0 += 8u * AHEAD) {
        f16vec4 c[AHEAD];
        [[unroll]] for (uint e = 0u; e < AHEAD; e++) { c[e] = v.v[(kh * RING + (first + min(j0 + 8u * e, n - 1u)) % RING) * 32u + l]; }
        [[unroll]] for (uint e = 0u; e < AHEAD; e++) {
            uint j = j0 + 8u * e;
            if (j < n) {
                vec4 w = exp(sm[j] - m), b = vec4(c[e]);
                z += w;
                [[unroll]] for (uint h = 0u; h < G; h++) { a[h] += b * w[h]; }
            }
        }
    }
    barrier();
    [[unroll]] for (uint h = 0u; h < G; h++) { sm[(sg * G + h) * 32u + l] = a[h]; }
    if (l == 0u) { red[sg] = z; }
    barrier();
    uint i = LANE;
    if (i < G * 32u) {
        vec4 s = vec4(0.0);
        z = vec4(0.0);
        [[unroll]] for (uint j = 0u; j < 8u; j++) { s += sm[j * G * 32u + i]; z += red[j]; }
        o.v[(y * HK + kh) * G * 32u + i] = s / z[i / 32u];
    }
}
