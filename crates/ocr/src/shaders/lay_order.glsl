#version 450
#include "../../../chat/src/shaders/common.glsl"
// The reading order of the queries by pairs: `x` [n][2][64] f32 has two sides of each, and side one of i times
// side two of j says for i < j how sure i comes before j. `y` [n][n]: the chance that query i comes before
// query t, at row t.
// Grid: y = queries.
layout(local_size_x = 32) in;
layout(push_constant) uniform Pc { V4 x; F1 y; uint n; };

void main() {
    uint t = gl_WorkGroupID.y;
    for (uint i = gl_SubgroupInvocationID; i < n; i += 32u) {
        uint a = min(i, t), b = max(i, t);
        float s = 0.0;
        [[unroll]] for (uint d = 0u; d < 16u; d++) { s += dot(x.v[a * 32u + d], x.v[b * 32u + 16u + d]); }
        // (the chance that a is before b)
        float p = 1.0 / (1.0 + exp(-s / 8.0));
        y.v[t * n + i] = i == t ? 0.0 : i < t ? p : 1.0 - p;
    }
}
