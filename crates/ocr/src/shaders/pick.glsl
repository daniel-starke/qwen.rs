#version 450
#include "../../../chat/src/shaders/common.glsl"
// The best token of each row of the logits `x` [n][N] f32, of equal ones the first: `y` [n], the token and
// the bits of its logit.
// Grid: y = rows.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint N = 59392;
layout(push_constant) uniform Pc { V4 x; V2U y; };
shared vec2 best[8];
shared uint id[8];

void main() {
    uint l = LANE, at = gl_WorkGroupID.y * (N / 4u), own = 0u;
    float top = -3e38;
    for (uint i = l; i < N / 4u; i += 256u) {
        vec4 v = x.v[at + i];
        [[unroll]] for (uint c = 0u; c < 4u; c++) {
            if (v[c] > top) { top = v[c]; own = i * 4u + c; }
        }
    }
    float m = subgroupMax(top);
    own = subgroupMin(top == m ? own : ~0u);
    if (gl_SubgroupInvocationID == 0u) { best[gl_SubgroupID].x = m; id[gl_SubgroupID] = own; }
    barrier();
    if (l > 0u) { return; }
    m = best[0].x;
    own = id[0];
    [[unroll]] for (uint g = 1u; g < 8u; g++) {
        if (best[g].x > m || (best[g].x == m && id[g] < own)) { m = best[g].x; own = id[g]; }
    }
    y.v[gl_WorkGroupID.y] = uvec2(own, floatBitsToUint(m));
}
