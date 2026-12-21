// What the kernels for the routed experts share.
//
// `tab` has the address of each of a layer's experts, in VRAM or in host
// memory, which is then read in place. An expert is its gate and up [512][2048]
// and down [2048][512], 4 bits a weight, the even element of a row in a byte's low
// half: int4, or the code of `trellis.glsl`.
// `rs` has one scale per row of those, by the expert's number.
#extension GL_EXT_buffer_reference_uvec2 : require

// scales of an expert, uvec4 of its gate and up together
#define SCALES (2u * FE + W)
#define GU4 (2u * FE * (W / 32u))

struct Pick { uint id; float w; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Picks { Pick v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Table { uvec2 at[]; };
// a pick resolved: its expert's address, the slot in VRAM that is to keep what is read
// from there (0: none), its number and weight
struct Res { uvec2 at; uvec2 keep; uint id; float w; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Ress { Res v[]; };

// The neuron of row `r` of gate or up: of every 64 rows the first half holds the
// even ones.
uint neuron(uint r) {
    uint o = r & 63u;
    return (r & ~63u) + (o < 32u ? 2u * o : 2u * (o - 32u) + 1u);
}
// The 4 even and the 4 odd of 8 elements, int4.
vec4 even(uint v) { return vec4(unpack8(int((v << 4u) & 0xF0F0F0F0u)) >> int8_t(4)); }
vec4 odd(uint v) { return vec4(unpack8(int(v & 0xF0F0F0F0u)) >> int8_t(4)); }
