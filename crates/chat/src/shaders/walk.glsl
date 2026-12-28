// The order in which a delta-net's kernels go over the rows of a tree of drafts (`tree.glsl`), or of the path of it
// that stays: `n` steps, a byte each. Bits 0 to 3 are the row. A state that several rows follow is kept meanwhile: bits
// 4 and 5 say from which of up to 3 places a row starts, bits 6 and 7 in which its own state is kept; 0: it goes on from the step
// before, or nothing is kept.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Walk { uint n; uint steps[4]; };
uint step_of(uvec4 steps, uint t) { return (steps[t / 4u] >> (t % 4u * 8u)) & 255u; }
uvec4 steps_of(Walk w) { return uvec4(w.steps[0], w.steps[1], w.steps[2], w.steps[3]); }
