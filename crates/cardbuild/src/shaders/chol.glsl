#version 450
#include "common.glsl"
// The block `a` [128][128] (rows `ld` apart, its lower triangle) as L L^T: `l` [128][128] has L, zeros above
// its diagonal, and `x` L's inverse. A pivot that is not positive makes all of what follows NaN.
// One workgroup.
#define N 128u
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { F1 a; F1 l; F1 x; uint ld; };

// the lower triangle, row after row
shared float t[N * (N + 1u) / 2u];
#define AT(i, j) ((i) * ((i) + 1u) / 2u + (j))

void main() {
    uint r = LANE;
    for (uint c = 0u; c <= r; c++) { t[AT(r, c)] = a.v[r * ld + c]; }
    barrier();
    for (uint c = 0u; c < N; c++) {
        if (r >= c) {
            float s = t[AT(r, c)];
            for (uint i = 0u; i < c; i++) { s = fma(-t[AT(r, i)], t[AT(c, i)], s); }
            t[AT(r, c)] = s;
        }
        barrier();
        // (every lane divides by the pivot itself, which the diagonal's own then replaces)
        float p = t[AT(c, c)];
        p = p > 0.0 ? sqrt(p) : uintBitsToFloat(0x7FC00000u);
        barrier();
        if (r >= c) { t[AT(r, c)] = r == c ? p : t[AT(r, c)] / p; }
        barrier();
    }
    for (uint c = 0u; c < N; c++) { l.v[r * N + c] = c <= r ? t[AT(r, c)] : 0.0; }
    // a column of the inverse a lane, from its diagonal down
    for (uint i = 0u; i < N; i++) {
        float s = i == r ? 1.0 : 0.0;
        for (uint j = r; j < i; j++) { s = fma(-t[AT(i, j)], x.v[j * N + r], s); }
        x.v[i * N + r] = i < r ? 0.0 : s / t[AT(i, i)];
    }
}
