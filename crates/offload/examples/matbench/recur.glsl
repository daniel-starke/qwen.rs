#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
// The gated delta-net recurrence over N positions (`matbench recur`), per
// value head h with key head h / 2:
//   st *= g;  a = st^T k;  d = (v - a) beta;  st += k (x) d;  o = st^T q
//
// A column of a head's state only mixes with itself, so a subgroup keeps its
// columns in registers over all N positions, without shared memory and
// barriers:
//   -DCOL  32 columns, a lane one with all 128 rows: no sums across lanes
//   else   4 NV columns, a lane 4 rows of each: subgroup sums over the rows
//   st [H][128 columns][128 rows], k, q [N][16][128] (q with 1 / sqrt(128)
//   in it), v, o [N][H][128], bg [N][H] (beta, g)
// Grid: x = H 128 / (columns SG).
#ifndef NV
#define NV 1u
#endif
#define H 32u
layout(local_size_x_id = 0) in;
layout(set = 0, binding = 0, std430) buffer St { vec4 st[]; };
layout(set = 0, binding = 1, std430) readonly buffer Kk { vec4 kk[]; };
layout(set = 0, binding = 2, std430) readonly buffer Qq { vec4 qq[]; };
layout(set = 0, binding = 3, std430) readonly buffer Vv { vec4 vv[]; };
#ifdef COL
layout(set = 0, binding = 4, std430) writeonly buffer Oo { float oo[]; };
#else
layout(set = 0, binding = 4, std430) writeonly buffer Oo { vec4 oo[]; };
#endif
layout(set = 0, binding = 5, std430) readonly buffer Bg { vec2 bg[]; };
layout(push_constant) uniform Pc { uint n; };

#ifdef COL
void main() {
    uint l = gl_SubgroupInvocationID;
    uint g = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID, h = g / 4u;
    uint j = (g & 3u) * 32u + l, at = (h * 128u + j) * 32u;
    vec4 s[32];
    [[unroll]] for (uint i = 0u; i < 32u; i++) { s[i] = st[at + i]; }
    for (uint t = 0u; t < n; t++) {
        uint kb = (t * 16u + h / 2u) * 32u;
        vec2 b = bg[t * H + h];
        vec4 k[32];
        vec4 a = vec4(0.0);
        [[unroll]] for (uint i = 0u; i < 32u; i++) {
            k[i] = kk[kb + i];
            a = fma(s[i], k[i], a);
        }
        uint vb = (t * H + h) * 32u + j / 4u;
        float d = (vv[vb][j & 3u] - b.y * (a.x + a.y + a.z + a.w)) * b.x;
        vec4 o = vec4(0.0);
        [[unroll]] for (uint i = 0u; i < 32u; i++) {
            s[i] = fma(k[i], vec4(d), b.y * s[i]);
            o = fma(s[i], qq[kb + i], o);
        }
        oo[vb * 4u + (j & 3u)] = o.x + o.y + o.z + o.w;
    }
    [[unroll]] for (uint i = 0u; i < 32u; i++) { st[at + i] = s[i]; }
}
#else
void main() {
    uint l = gl_SubgroupInvocationID;
    uint c = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * NV; // in fours
    uint h = c / 32u, j = c % 32u;
    vec4 s[4u * NV];
    [[unroll]] for (uint i = 0u; i < 4u * NV; i++) { s[i] = st[(4u * c + i) * 32u + l]; }
#ifdef AHEAD
    // the next position's inputs load while this one computes
    uint kb = h / 2u * 32u + l;
    vec4 k1 = kk[kb], q1 = qq[kb];
    vec2 b1 = bg[h];
    vec4 v1 = vv[h * 32u + j];
#endif
    for (uint t = 0u; t < n; t++) {
#ifdef AHEAD
        vec4 k = k1, q = q1, vj = v1;
        vec2 b = b1;
        uint t1 = min(t + 1u, n - 1u);
        kb = (t1 * 16u + h / 2u) * 32u + l;
        k1 = kk[kb];
        q1 = qq[kb];
        b1 = bg[t1 * H + h];
        v1 = vv[(t1 * H + h) * 32u + j];
#else
        uint kb = (t * 16u + h / 2u) * 32u + l;
        vec4 k = kk[kb], q = qq[kb];
        vec2 b = bg[t * H + h];
#endif
        vec4 a[NV];
        [[unroll]] for (uint m = 0u; m < NV; m++) {
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                s[4u * m + i] *= b.y;
                a[m][i] = dot(s[4u * m + i], k);
            }
            a[m] = subgroupAdd(a[m]);
        }
        [[unroll]] for (uint m = 0u; m < NV; m++) {
#ifdef AHEAD
            vec4 d = (vj - a[m]) * b.x, o;
#else
            vec4 d = (vv[(t * H + h) * 32u + j + m] - a[m]) * b.x, o;
#endif
            [[unroll]] for (uint i = 0u; i < 4u; i++) {
                s[4u * m + i] += k * d[i];
                o[i] = dot(s[4u * m + i], q);
            }
            o = subgroupAdd(o);
            if (l == m) { oo[(t * H + h) * 32u + j + m] = o; }
        }
    }
    [[unroll]] for (uint i = 0u; i < 4u * NV; i++) { st[(4u * c + i) * 32u + l] = s[i]; }
}
#endif
