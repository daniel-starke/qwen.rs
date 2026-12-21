#version 450
#include "common.glsl"
#include "trellis.glsl"
#include "dense_t.glsl"
// The levels of a dense matrix in the trellis code as f16 [rows][32 nq], a + r2 b with two
// codes, without the rows' scales: what a piece's kernels multiply with (`gemm.glsl`, `mix.glsl`
// with WF).
// Grid: x = rows nq / 128, rounded up.
layout(local_size_x = 128) in;
layout(constant_id = 0) const uint CODES = 2;
layout(push_constant) uniform Pc { U4 w; U4 w2; F1 r2; H4 o; uint rows; uint nq; uint span; };

void main() {
    uint at = gl_GlobalInvocationID.x, r = at / nq;
    if (r >= rows) { return; }
    uint to = follow_at(r, at - r * nq, nq, span, rows);
    vec4 a[8];
    levels_of(w.v[at], w.v[to], a);
    if (CODES == 2u) {
        vec4 b[8];
        levels_of(w2.v[at], w2.v[to], b);
        add_code(a, b, r2.v[r]);
    }
    [[unroll]] for (uint j = 0u; j < 8u; j++) { o.v[at * 8u + j] = f16vec4(a[j]); }
}
