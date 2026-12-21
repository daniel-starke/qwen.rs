#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
// The 512 blocks with the highest scores of one query (`matbench index`),
// unordered: two counting passes over the f16 scores' bits (not negative, so
// they order as integers) find the 512th best score exactly, a third pass
// collects the blocks. Of equal scores at the limit any may win. ~0 fills
// the list when the query has fewer blocks.
//   s [Q][nb] f16 (nb a multiple of 8), sel [Q][512]
// Grid: x = queries; query x sees the blocks [0, (p0 + x + 1) / 4).
#define TOP 512u
layout(local_size_x = 1024) in;
layout(set = 0, binding = 0, std430) readonly buffer Sb { uvec4 s[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Sl { uint sel[]; };
layout(push_constant) uniform Pc { uint nb; uint p0; uint q0; };

shared uint hist[1024];
shared uint part[33];
shared uint cut;    // bin of the 512th score
shared uint above;  // scores in higher bins
shared uint cnt, ties;

// Finds the bin that holds the 512th value; `base` values are above all bins.
void find(uint bins, uint base) {
    uint i = gl_LocalInvocationID.x, sg = gl_SubgroupID;
    // bins in descending order along the invocations
    uint b = bins - 1u - i;
    uint c = i < bins ? hist[b] : 0u;
    uint in_sg = subgroupAdd(c);
    if (subgroupElect()) { part[sg] = in_sg; }
    barrier();
    uint up = base;
    for (uint k = 0u; k < sg; k++) { up += part[k]; }
    up += subgroupExclusiveAdd(c);
    if (i < bins && up < TOP && up + c >= TOP) { cut = b; above = up; }
    barrier();
}

void main() {
    uint y = q0 + gl_WorkGroupID.x, i = gl_LocalInvocationID.x;
    uint n = min((p0 + gl_WorkGroupID.x + 1u) / 4u, nb);
    uint at = y * (nb / 8u), ng = (n + 7u) / 8u;
    hist[i] = 0u;
    if (i == 0u) { cut = 0u; above = 0u; cnt = 0u; ties = 0u; }
    if (i < TOP) { sel[y * TOP + i] = ~0u; }
    barrier();
    if (n <= TOP) {
        if (i < n) { sel[y * TOP + i] = i; }
        return;
    }
    for (uint g = i; g < ng; g += 1024u) {
        uvec4 v = s[at + g];
        for (uint k = 0u; k < 8u; k++) {
            if (g * 8u + k < n) { atomicAdd(hist[(v[k / 2u] >> (16u * (k & 1u) + 5u)) & 1023u], 1u); }
        }
    }
    barrier();
    find(1024u, 0u);
    uint hi = cut, ab = above;
    barrier();
    hist[i] = 0u;
    barrier();
    for (uint g = i; g < ng; g += 1024u) {
        uvec4 v = s[at + g];
        for (uint k = 0u; k < 8u; k++) {
            uint a = (v[k / 2u] >> (16u * (k & 1u))) & 0x7FFFu;
            if (g * 8u + k < n && (a >> 5u) == hi) { atomicAdd(hist[a & 31u], 1u); }
        }
    }
    barrier();
    find(32u, ab);
    uint lim = hi << 5u | cut, room = TOP - above;
    for (uint g = i; g < ng; g += 1024u) {
        uvec4 v = s[at + g];
        for (uint k = 0u; k < 8u; k++) {
            uint a = (v[k / 2u] >> (16u * (k & 1u))) & 0x7FFFu;
            if (g * 8u + k < n && a >= lim) {
                if (a > lim || atomicAdd(ties, 1u) < room) { sel[y * TOP + atomicAdd(cnt, 1u)] = g * 8u + k; }
            }
        }
    }
}
