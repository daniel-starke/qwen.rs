#version 450
#include "common.glsl"
#include "level.glsl"
// The trellis code of groups of rows (`cardbuild::qwen4::trellis::encode`, which this does the same
// as): Viterbi over the 256 states of what follows a weight, with GPTQ's feedback along each path.
// A workgroup encodes one group, an invocation is a state. `rows` lists each group's `cr` rows,
// the chain's last row first; `w` [..][k] the weights, `s` a scale a row, `m` [k][k] and `d` [k]
// the feedback (`trellis::Feedback`) of the rows of a matrix, one after the other `each` (0 or 1)
// times every `per` rows. Writes the codes `c` (a byte a weight), the levels `q` and in `e`
// [..][k] each row's errors in the encoder's order.
// Grid: the groups.
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
layout(local_size_x = 256) in;
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B1 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer E1 { float v[]; };
layout(push_constant) uniform Pc { F1 w; F1 s; F1 m; F1 d; F1 q; B1 c; E1 e; U1 rows; uint k; uint per; uint cr; uint each; };

// (`trellis::DELAY`, `STEP`)
#define DELAY 48u
#define STEP 16u
#define OPEN (DELAY + STEP)

// for each open weight and state: the code two weights on in the chain
shared uint8_t ring[OPEN][256];
shared vec2 ct[256];
shared float mc[OPEN], red[8];
shared uint ix[8], sb;


// the column of the `j`th weight the encoder visits (`trellis::order`)
uint col(uint j, uint l) {
    uint u = k - 1u - j, p = u % l;
    return 2u * ((p >> 1u) * 32u + u / l) + (p & 1u);
}

void main() {
    uint a = LANE, lane = gl_SubgroupInvocationID, wp = gl_SubgroupID;
    uint l = k / 32u, all = cr * l, g0 = GROUP * cr;
    uint x0 = rows.v[g0] / per * each;
    uint mo = x0 * k * k, dof = x0 * k;
    for (uint r = 0u; r < cr; r++) {
        uint o = rows.v[g0 + r] * k;
        for (uint i = a; i < k; i += 256u) { e.v[o + i] = w.v[o + col(i, l)]; }
    }
    memoryBarrierBuffer();
    barrier();
    for (uint j0 = 0u; j0 < k; j0 += l) {
        float cost = 0.0;
        uint c0 = 0u, jr = 0u;
        for (uint g = 0u; g < all; g++) {
            uint ri = g / l, j = j0 + g % l;
            uint low = max(c0, ri * l), row = rows.v[g0 + ri], o = row * k;
            float sc = s.v[row];
            uint mj = mo + j * k;
            float x = 0.0;
            for (uint i = a; i < j; i += 256u) { x += m.v[mj + i] * e.v[o + i]; }
            x = subgroupAdd(x);
            if (lane == 0u) { red[wp] = x; }
            if (a < g - low) { mc[a] = -sc * m.v[mj + j0 + low - ri * l + a]; }
            barrier();
            float t = w.v[o + col(j, l)];
            [[unroll]] for (uint i = 0u; i < 8u; i++) { t += red[i]; }
            uint st = a, p = jr;
            for (uint i = g - low; i > 0u; i--) {
                p = p == 0u ? OPEN - 1u : p - 1u;
                uint b = uint(ring[p][st]);
                t += mc[i - 1u] * level(b << 8u | st);
                st = b * 16u + (st >> 4u);
            }
            ct[a] = vec2(cost, t);
            barrier();
            float best = 3.4e38, dj = d.v[dof + j];
            uint bb = 0u;
            [[unroll]] for (uint b = 0u; b < 16u; b++) {
                vec2 v = ct[b * 16u + (a >> 4u)];
                float y = v.y - sc * level(b << 8u | a), cc = v.x + dj * y * y;
                // (the chain's last byte follows itself)
                if (g < 2u ? b == (a & 15u) : cc < best) { best = cc; bb = b; }
            }
            cost = best;
            ring[jr][a] = uint8_t(bb);
            jr = jr + 1u == OPEN ? 0u : jr + 1u;
            barrier();
            bool last = g + 1u == all;
            if ((g + 1u) % STEP != 0u && !last) { continue; }
            // the least cost, the first state of it
            float mn = subgroupMin(cost);
            uint mi = subgroupMin(cost == mn ? a : 0xFFFFFFFFu);
            if (lane == 0u) { red[wp] = mn; ix[wp] = mi; }
            barrier();
            mn = red[0];
            mi = ix[0];
            for (uint i = 1u; i < 8u; i++) {
                if (red[i] < mn) { mn = red[i]; mi = ix[i]; }
            }
            cost -= mn;
            uint cu = last ? all : (g + 1u > DELAY ? g + 1u - DELAY : 0u);
            if (cu > c0) {
                // the state at weight cu - 1; paths through another than the best's end
                st = a;
                p = jr;
                for (uint i = g + 1u; i > cu; i--) {
                    p = p == 0u ? OPEN - 1u : p - 1u;
                    st = uint(ring[p][st]) * 16u + (st >> 4u);
                }
                if (a == mi) { sb = st; }
                barrier();
                if (st != sb) { cost = 1e30; }
                if (a == 0u) {
                    st = sb;
                    for (uint i = cu; i > c0; i--) {
                        p = p == 0u ? OPEN - 1u : p - 1u;
                        uint b = uint(ring[p][st]), r = rows.v[g0 + (i - 1u) / l], cj = j0 + (i - 1u) % l;
                        uint at = r * k + col(cj, l);
                        float v = level(b << 8u | st);
                        c.v[at] = uint8_t(st & 15u);
                        q.v[at] = v;
                        e.v[r * k + cj] = w.v[at] - s.v[r] * v;
                        st = b * 16u + (st >> 4u);
                    }
                }
                c0 = cu;
            }
            memoryBarrierBuffer();
            barrier();
        }
    }
}
