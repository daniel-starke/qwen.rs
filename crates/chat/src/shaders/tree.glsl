// A call of a few positions whose rows are a tree of drafts: each follows an earlier row, not always the one
// before it. A row's position is that of the call's first one plus its depth, its keys and values stand where
// the row's number puts them (`mu_move.glsl` brings those of the path that the text takes to their places).
// `n`: the rows, 0 if they are one text; `depth` by row; `path` [row][depth]: the rows on the way to a row, it
// among them.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tree { uint n; uint depth[32]; uint path[1024]; };
// (a call that is never one has no table)
bool is_tree(Tree t) { return any(notEqual(uvec2(t), uvec2(0u))) && t.n > 0u; }
uint depth_of(Tree t, uint row) { return is_tree(t) ? t.depth[row] : row; }
