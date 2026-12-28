// Rows of activations for the int8 products (`mul8.glsl`): one scale a row, its largest element at 127.
// NL: the workgroup's lanes, a row's or a part of it.
shared vec2 part[NL / 32u];

// the sum and the largest one of all lanes' values
vec2 over_all(float s, float m) {
    vec2 v = vec2(subgroupAdd(s), subgroupMax(m));
    if (gl_SubgroupInvocationID == 0u) { part[gl_SubgroupID] = v; }
    barrier();
    v = vec2(0.0);
    [[unroll]] for (uint g = 0u; g < NL / 32u; g++) { v = vec2(v.x + part[g].x, max(v.y, part[g].y)); }
    barrier();
    return v;
}

float largest(vec4 a) {
    a = abs(a);
    return max(max(a.x, a.y), max(a.z, a.w));
}

uint four(vec4 a) { return pack32(i8vec4(round(a))); }
