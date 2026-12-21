#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// `att.glsl`'s attention for one or a few queries (`matbench attn`), where
// its two workgroups a query leave the card idle: three steps of many small
// workgroups, scores and probabilities in a buffer.
//   STEP 0  scores of one block (4 keys) x 8 heads a subgroup.
//           Grid: x = 2 * 520 / SG, y = queries
//   STEP 1  softmax of one head. Grid: x = 16, y = queries
//   STEP 2  128 value columns of 8 heads, 33 blocks a subgroup.
//           Grid: x = 2 * 2, y = queries
//   s [Q][16 heads][520 blocks][4]
#define BLK 520u
#if STEP == 0
layout(local_size_x = 256) in;
#else
layout(local_size_x = 512) in;
#endif
layout(set = 0, binding = 0, std430) readonly buffer Kb { f16vec4 k[]; };
layout(set = 0, binding = 1, std430) readonly buffer Vb { f16vec4 v[]; };
layout(set = 0, binding = 2, std430) readonly buffer Qb { f16vec4 qq[]; };
layout(set = 0, binding = 3, std430) readonly buffer Sl { uint sel[]; };
layout(set = 0, binding = 4, std430) writeonly buffer Ob { vec4 o[]; };
layout(set = 0, binding = 5, std430) buffer Sb { vec4 s[]; };
layout(push_constant) uniform Pc { uint p0; uint q0; };

// first key of entry `e` of query y's list, ~0 = none
uint block(uint e, uint y, uint t) {
    uint b = ~0u;
    if (e < 512u) { b = sel[y * 512u + e]; } else if (e == 512u) { b = (t + 1u) / 4u; }
    return b == ~0u || b * 4u > t ? ~0u : b * 4u;
}

#if STEP == 0
void main() {
    uint y = q0 + gl_WorkGroupID.y, t = p0 + gl_WorkGroupID.y, l = gl_SubgroupInvocationID;
    uint i = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID, g = i / BLK, e = i % BLK;
    uint p = block(e, y, t);
    vec4 a[8];
    if (p == ~0u) {
        [[unroll]] for (uint h = 0u; h < 8u; h++) { a[h] = vec4(-1e30); }
    } else {
        [[unroll]] for (uint h = 0u; h < 8u; h++) { a[h] = vec4(0.0); }
        f16vec4 kv[8];
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            kv[j] = k[(p + j / 2u) * 128u + g * 64u + l * 2u + (j & 1u)];
        }
        bvec4 live = lessThanEqual(uvec4(p) + uvec4(0u, 1u, 2u, 3u), uvec4(t));
        [[unroll]] for (uint h = 0u; h < 8u; h++) {
            uint qb = ((y * 2u + g) * 8u + h) * 64u + l * 2u;
            vec4 q0 = vec4(qq[qb]), q1 = vec4(qq[qb + 1u]);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                a[h][j] = dot(q0, vec4(kv[2u * j])) + dot(q1, vec4(kv[2u * j + 1u]));
            }
            a[h] = mix(vec4(-1e30), subgroupAdd(a[h]), live);
        }
    }
    if (l < 8u) { s[((y * 2u + g) * 8u + l) * BLK + e] = a[l]; }
}
#elif STEP == 1
shared float red[16];
void main() {
    uint y = q0 + gl_WorkGroupID.y, i = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    uint at = (y * 16u + gl_WorkGroupID.x) * BLK;
    // entry 512, the incomplete block, goes to the first lane
    vec4 a = s[at + i], b = i == 0u ? s[at + 512u] : vec4(-1e30);
    vec4 m4 = max(a, b);
    float m = subgroupMax(max(max(m4.x, m4.y), max(m4.z, m4.w)));
    if (subgroupElect()) { red[sg] = m; }
    barrier();
    [[unroll]] for (uint j = 0u; j < 16u; j++) { m = max(m, red[j]); }
    barrier();
    a = exp(a - m);
    b = exp(b - m);
    float z = subgroupAdd(dot(a + b, vec4(1.0)));
    if (subgroupElect()) { red[sg] = z; }
    barrier();
    z = 0.0;
    [[unroll]] for (uint j = 0u; j < 16u; j++) { z += red[j]; }
    s[at + i] = a / z;
    if (i == 0u) { s[at + 512u] = b / z; }
}
#else
shared vec4 part[16 * 8 * 32];
void main() {
    uint y = q0 + gl_WorkGroupID.y, t = p0 + gl_WorkGroupID.y, l = gl_SubgroupInvocationID;
    uint g = gl_WorkGroupID.x / 2u, c = (gl_WorkGroupID.x & 1u) * 32u + l, sg = gl_SubgroupID;
    vec4 a[8];
    [[unroll]] for (uint h = 0u; h < 8u; h++) { a[h] = vec4(0.0); }
    for (uint e = sg; e <= 512u; e += 16u) {
        uint p = block(e, y, t);
        if (p == ~0u) { continue; }
        vec4 w[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) { w[j] = vec4(v[(p + j) * 128u + g * 64u + c]); }
        [[unroll]] for (uint h = 0u; h < 8u; h++) {
            vec4 pr = s[((y * 2u + g) * 8u + h) * BLK + e];
            [[unroll]] for (uint j = 0u; j < 4u; j++) { a[h] = fma(w[j], vec4(pr[j]), a[h]); }
        }
    }
    [[unroll]] for (uint h = 0u; h < 8u; h++) { part[(sg * 8u + h) * 32u + l] = a[h]; }
    barrier();
    if (sg < 8u) {
        vec4 z = vec4(0.0);
        [[unroll]] for (uint j = 0u; j < 16u; j++) { z += part[(j * 8u + sg) * 32u + l]; }
        o[((y * 2u + g) * 8u + sg) * 64u + c] = z;
    }
}
#endif
