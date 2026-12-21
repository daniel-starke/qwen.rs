// Reading a dense matrix in the trellis code (`cardbuild::qwen4::trellis::follow_dense`), after
// `common.glsl` and `trellis.glsl`. A row has `nq` uvec4 of codes, 32 weights each.

// where what follows uvec4 `i` of row `r` is: in the row, else at the start of the row 16 further
// on, which the last rows of a block of 16 `span` and of the matrix do not have
uint follow_at(uint r, uint i, uint nq, uint span, uint all) {
    uint j = i + 2u;
    if (j < nq) { return r * nq + j; }
    bool more = (r / 16u + 1u) % span != 0u && r + 16u < all;
    return more ? (r + 16u) * nq + j - nq : r * nq + i;
}
// The 32 levels of the codes `v`, which `n` follow, in the order of the elements.
void levels_of(uvec4 v, uvec4 n, out vec4 q[8]) {
    [[unroll]] for (uint j = 0u; j < 4u; j++) {
        uint m = ((v[j] >> 4u) & 0x0F0F0F0Fu) | ((n[j] << 4u) & 0xF0F0F0F0u);
        vec4 e = vec4(unpack8(int(four(v[j], m)))), o = vec4(unpack8(int(four(m, n[j]))));
        q[2u * j] = vec4(e.x, o.x, e.y, o.y);
        q[2u * j + 1u] = vec4(e.z, o.z, e.w, o.w);
    }
}
// `a` + `s` `b`, rounded the same in every kernel
void add_code(inout vec4 a[8], vec4 b[8], float s) {
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        precise vec4 v = fma(b[j], vec4(s), a[j]);
        a[j] = v;
    }
}
