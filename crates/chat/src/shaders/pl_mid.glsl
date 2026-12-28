#version 450
#include "common.glsl"
#extension GL_KHR_shader_subgroup_shuffle : require
// The input of a feed-forward part's down matrix in a piece: rows of K values [n][K] f16, `pl_gemm.glsl`'s
// SwiGLU, transformed by orthonormal Hadamard matrices of B, as int8 with a scale per row, of every 32 elements
// the even ones first: what `pl_glu.glsl` and `pl_quant.glsl` do in two steps, faster for a few positions.
// A workgroup takes a row, a subgroup N blocks of it, so that nothing goes through VRAM in between, and the
// subgroups share the row's largest value only.
// Grid: y = positions.
layout(local_size_x_id = 3) in;
layout(constant_id = 0) const uint K = 17408;
layout(constant_id = 1) const uint B = 1024;
layout(constant_id = 2) const uint N = 1;
// a block's vec4 a lane
const uint T = B / 128u;
layout(push_constant) uniform Pc { H4 x; U1 q; F1 ts; };
#include "glu.glsl"
shared float mx[K / (B * N)];

void main() {
    uint l = gl_SubgroupInvocationID, at = gl_WorkGroupID.y * (K / 4u) + gl_SubgroupID * (N * T * 32u) + l;
    // (in f16, whose rounding is far below that to int8)
    f16vec4 v[N * T];
    [[unroll]] for (uint j = 0u; j < N * T; j++) {
        f16vec4 a = x.v[at + j * 32u];
        // the transform's matrix is a product over the index bits: the two lowest within a vec4, five
        // across the lanes, the others over a lane's own
        a = a.xxzz + f16vec4(a.y, -a.y, a.w, -a.w);
        a = a.xyxy + f16vec4(a.zw, -a.zw);
        [[unroll]] for (uint b = 1u; b < 32u; b <<= 1u) {
            uvec2 o = subgroupShuffleXor(uvec2(packFloat2x16(a.xy), packFloat2x16(a.zw)), b);
            f16vec4 p = f16vec4(unpackFloat2x16(o.x), unpackFloat2x16(o.y));
            a = (l & b) == 0u ? a + p : p - a;
        }
        v[j] = a;
    }
    f16vec4 most = f16vec4(0.0);
    [[unroll]] for (uint n = 0u; n < N; n++) {
        [[unroll]] for (uint b = 1u; b < T; b <<= 1u) {
            [[unroll]] for (uint s = 0u; s < T; s++) {
                if ((s & b) == 0u) {
                    f16vec4 p = v[n * T + s], m = v[n * T + s + b];
                    v[n * T + s] = p + m;
                    v[n * T + s + b] = p - m;
                }
            }
        }
        [[unroll]] for (uint s = 0u; s < T; s++) { most = max(most, abs(v[n * T + s])); }
    }
    mx[gl_SubgroupID] = subgroupMax(float(max(max(most.x, most.y), max(most.z, most.w))));
    barrier();
    float m = 1e-22;
    [[unroll]] for (uint j = 0u; j < K / (B * N); j++) { m = max(m, mx[j]); }
    if (LANE == 0u) { ts.v[gl_WorkGroupID.y] = m / 127.0 * inversesqrt(float(B)) / GLU_PART; }
    [[unroll]] for (uint j = 0u; j < N * T; j++) {
        i8vec4 b = i8vec4(clamp(roundEven(vec4(v[j]) * (127.0 / m)), -127.0, 127.0));
        // two lanes' bytes make a word: the even elements the lower one's, the odd ones the other's
        uint own = pack32(u8vec4(b.x, b.z, b.y, b.w)), p = subgroupShuffleXor(own, 1u);
        uint word = (l & 1u) == 0u ? (own & 0xFFFFu) | (p << 16u) : (p >> 16u) | (own & 0xFFFF0000u);
        uint e = at + j * 32u;
        q.v[(e & ~7u) + ((e & 7u) >> 1u) + (e & 1u) * 4u] = word;
    }
}
