#version 450
#include "../../../chat/src/shaders/common.glsl"
// A feature map on its way from one convolution of the decoder to the next: `y` [phases][ih][iw][cs]
// f16 (a phase's pixels up to a multiple of 16), what a transposed convolution of stride `st` x `sf`
// made (`conv.glsl`), plus
// the shortcut `p` [ih][iw][cs], each of its pixels for all phases. With FOLD the channels of a pixel
// are the frequencies too: [ih][ci][8].
// Goes to `raw` [ih st][iw sf][ci] as it is, and to `o` [ih st + 2 bd][iw sf + 2 bd][ci] as
// v + sin(a v)^2 b with a border of zeros, `a` and `b` by column (frequency), with BYC by channel.
// With PLAIN it stays v.
// Of the source's channels those from `c0` on are taken. Any of p, raw, o may be null.
// Grid: x = (iw sf + 2 bd) ci / 1024, y = ih st + 2 bd.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc {
    H4 y; H4 p; H4 raw; H4 o; F1 a; F1 b;
    uint ih; uint iw; uint ci; uint cs; uint c0; uint st; uint sf; uint bd; uint flags;
};
const uint BYC = 1u, FOLD = 2u, PLAIN = 4u;
layout(buffer_reference, std430, buffer_reference_align = 2) buffer S1 { float16_t v[]; };

bool there(H4 q) { return uvec2(q) != uvec2(0u); }

vec4 value(uint py, uint px, uint c) {
    if ((flags & FOLD) != 0u) {
        vec4 v;
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            uint i = py * cs + (4u * c + e) * iw + px;
            v[e] = float(S1(uvec2(y)).v[i]) + float(S1(uvec2(p)).v[i]);
        }
        return v;
    }
    uint at = (py / st * iw + px / sf) * (cs / 4u) + c0 / 4u + c;
    uint phase = py % st * sf + px % sf;
    vec4 v = vec4(y.v[phase * ((ih * iw + 15u) & ~15u) * (cs / 4u) + at]);
    return there(p) ? v + vec4(p.v[at]) : v;
}

void main() {
    uint c4 = ci / 4u, i = gl_WorkGroupID.x * 256u + LANE, oh = ih * st, ow = iw * sf, w = (ow + 2u * bd) * c4;
    if (i >= w) { return; }
    // (what lies before the map is a large number)
    uint py = gl_WorkGroupID.y - bd, px = i / c4 - bd, c = i % c4;
    vec4 v = vec4(0.0);
    if (py < oh && px < ow) {
        v = value(py, px, c);
        if (there(raw)) { raw.v[(py * ow + px) * c4 + c] = f16vec4(v); }
        if (there(o) && (flags & PLAIN) == 0u) {
            bool byc = (flags & BYC) != 0u;
            vec4 af = byc ? V4(uvec2(a)).v[c] : vec4(a.v[px]), bf = byc ? V4(uvec2(b)).v[c] : vec4(b.v[px]);
            vec4 s = sin(v * af);
            v += s * s * bf;
        }
    }
    if (there(o)) { o.v[gl_WorkGroupID.y * w + i] = f16vec4(v); }
}
