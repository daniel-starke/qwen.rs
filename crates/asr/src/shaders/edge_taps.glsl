#version 450
#include "../../../chat/src/shaders/common.glsl"
// The frames under a convolution over time as rows for its matrix: row t of `y` [n][5][N] f16 has the rows t - 2 d,
// t - d, .., t + 2 d of `x` [n][N] f32, zeros where there is none. With NORM each value goes through the norm over
// all of them, by `all` (`edge_all.glsl`) and by `w` [2][N], a weight and a bias.
// Grid: y = rows.
layout(local_size_x = 64) in;
layout(constant_id = 0) const uint N = 256;
layout(constant_id = 1) const bool NORM = true;
layout(push_constant) uniform Pc { V4 x; V2 all; V4 w; H4 y; uint n; uint d; };

void main() {
    uint t = gl_WorkGroupID.y;
    for (uint i = LANE; i < N / 4u; i += 64u) {
        [[unroll]] for (uint k = 0u; k < 5u; k++) {
            // (a row before the first one is one far behind the last)
            uint r = t + k * d - 2u * d;
            vec4 a = vec4(0.0);
            if (r < n) {
                a = x.v[r * (N / 4u) + i];
                if (NORM) { a = (a - all.v[0].x) * all.v[0].y * w.v[i] + w.v[N / 4u + i]; }
            }
            y.v[(t * 5u + k) * (N / 4u) + i] = f16vec4(a);
        }
    }
}
