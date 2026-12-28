#version 450
#include "common.glsl"
// Behind a call that was a tree (`tree.glsl`): the keys and values of the path that the text took go from the
// rows they were computed in to those of their positions: position `p0` + d gets row `from`[d], d < `n`, which
// is never before it. `tab`: the addresses of the layers' pages, `most` each (`pages.glsl`).
// With -DRING the drafter's, [heads][RING][128] f16, whose heads are those of all layers' keys and values.
// Grid: x = the layers' key heads.
layout(constant_id = 0) const uint HK = 2;
#include "pages.glsl"
#ifdef RING
layout(local_size_x = 128) in;
#else
layout(local_size_x = DA) in;
#endif
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Moves { uint p0; uint n; uint from[32]; };
#ifdef RING
layout(push_constant) uniform Pc { H1 kv; Moves m; };
#else
layout(push_constant) uniform Pc { Tab tab; Moves m; uint most; };
#endif
// rows of a call
const uint ROWS_AT_ONCE = 16u;

void main() {
    uint x = gl_WorkGroupID.x, c = LANE, p0 = m.p0, n = m.n;
#ifdef RING
    float16_t v[ROWS_AT_ONCE];
    [[unroll]] for (uint d = 0u; d < ROWS_AT_ONCE; d++) {
        if (d < n) { v[d] = kv.v[(x * RING + (p0 + m.from[d]) % RING) * 128u + c]; }
    }
    barrier();
    [[unroll]] for (uint d = 0u; d < ROWS_AT_ONCE; d++) {
        if (d < n) { kv.v[(x * RING + (p0 + d) % RING) * 128u + c] = v[d]; }
    }
#else
    uint t = x / HK * most, h = x % HK * PG;
    int8_t k[ROWS_AT_ONCE], v[ROWS_AT_ONCE];
    vec2 s = vec2(0.0);
    [[unroll]] for (uint d = 0u; d < ROWS_AT_ONCE; d++) {
        if (d < n) {
            uint p = p0 + m.from[d], r = h + p % PG;
            uint64_t page = tab.v[t + p / PG];
            k[d] = B1(page).v[r * DA + c];
            v[d] = B1(page + VALS).v[value_at(r, c)];
            if (c == d) { s = vec2(F1(page + SCALES).v[r], F1(page + SCALES).v[ROWS + r]); }
        }
    }
    barrier();
    [[unroll]] for (uint d = 0u; d < ROWS_AT_ONCE; d++) {
        if (d < n) {
            uint p = p0 + d, r = h + p % PG;
            uint64_t page = tab.v[t + p / PG];
            B1(page).v[r * DA + c] = k[d];
            B1(page + VALS).v[value_at(r, c)] = v[d];
            if (c == d) {
                F1(page + SCALES).v[r] = s.x;
                F1(page + SCALES).v[ROWS + r] = s.y;
            }
        }
    }
#endif
}
