#version 450
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
// GEMM on packed 4x8 dot products (`matbench gemm`), the same product and
// buffers as `gemm_cm.glsl` with int8 activations. -DW4: int4 weights, with
// the activation of every 64 elements stored as its even, then its odd
// ones; else int8.
//
// 256 threads compute 128 rows x 64 tokens, a thread RT rows x TT tokens
// (RT * TT = 32). Both operands pass through shared memory, 128 elements of
// K per step, loaded 16 bytes at a time.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint K = 2048;
layout(constant_id = 1) const uint ROWS = 1024;
layout(constant_id = 2) const uint RT = 4;
layout(constant_id = 3) const uint TT = 8;
layout(set = 0, binding = 0, std430) readonly buffer W { uvec4 w[]; };
layout(set = 0, binding = 1, std430) readonly buffer X { uvec4 x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer Y { float y[]; };
layout(set = 0, binding = 3, std430) readonly buffer Rs { float rs[]; };
layout(set = 0, binding = 4, std430) readonly buffer Ts { float ts[]; };
layout(push_constant) uniform Pc { uint tokens; uint xmask; };

// 128 elements = 8 uvec4 a row
shared uvec4 sw[128 * 8];
shared uvec4 sx[64 * 8];

uvec4 sx4(uvec4 v) { return v | ((v & 0x08080808u) * 0x1Eu); }

void main() {
    uint t = gl_LocalInvocationID.x;
    uint e = gl_WorkGroupID.z;
    uint r0 = gl_WorkGroupID.x * 128u, t0 = gl_WorkGroupID.y * 64u;
    uint xr = (e * tokens + t0) & xmask;
    uint rt = (t % (128u / RT)) * RT, tt = (t / (128u / RT)) * TT;
    int acc[32];
    [[unroll]] for (uint i = 0u; i < 32u; i++) { acc[i] = 0; }
    for (uint k = 0u; k < K / 16u; k += 8u) {
#ifdef W4
        // 512 loads of 32 weights: two a thread
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uint i = t + 256u * h, r = i / 4u, q = i % 4u;
            uvec4 v = w[(e * ROWS + r0 + r) * (K / 32u) + k / 2u + q];
            // per 64 elements: 32 even (2 uvec4), 32 odd
            uint d = r * 8u + (q & 2u) * 2u + (q & 1u);
            sw[d] = sx4(v & 0x0F0F0F0Fu);
            sw[d + 2u] = sx4((v >> 4u) & 0x0F0F0F0Fu);
        }
#else
        [[unroll]] for (uint h = 0u; h < 4u; h++) {
            uint i = t + 256u * h;
            sw[i] = w[(e * ROWS + r0 + i / 8u) * (K / 16u) + k + i % 8u];
        }
#endif
        [[unroll]] for (uint h = 0u; h < 2u; h++) {
            uint i = t + 256u * h;
            sx[i] = x[(xr + i / 8u) * (K / 16u) + k + i % 8u];
        }
        barrier();
        [[unroll]] for (uint q = 0u; q < 8u; q++) {
            ivec4 a[RT], b[TT];
            [[unroll]] for (uint i = 0u; i < RT; i++) { a[i] = ivec4(sw[(rt + i) * 8u + q]); }
            [[unroll]] for (uint j = 0u; j < TT; j++) { b[j] = ivec4(sx[(tt + j) * 8u + q]); }
            [[unroll]] for (uint i = 0u; i < RT; i++) {
                [[unroll]] for (uint j = 0u; j < TT; j++) {
                    int c = acc[i * TT + j];
                    c = dotPacked4x8AccSatEXT(a[i].x, b[j].x, c);
                    c = dotPacked4x8AccSatEXT(a[i].y, b[j].y, c);
                    c = dotPacked4x8AccSatEXT(a[i].z, b[j].z, c);
                    acc[i * TT + j] = dotPacked4x8AccSatEXT(a[i].w, b[j].w, c);
                }
            }
        }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < RT; i++) {
        float s = rs[e * ROWS + r0 + rt + i];
        [[unroll]] for (uint j = 0u; j < TT; j++) {
            y[(e * tokens + t0 + tt + j) * ROWS + r0 + rt + i] =
                float(acc[i * TT + j]) * s * ts[xr + tt + j];
        }
    }
}
