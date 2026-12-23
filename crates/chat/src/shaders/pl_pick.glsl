#version 450
#include "common.glsl"
#include "dims.glsl"
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
// Draws the token after a call of one position as `sampler::sample` does, and makes the next call's input
// of it, so that the calls of a run need nobody between them.
//   l     [vocab] logits, those of the tokens `from` on for PER vec4 a lane are there (and change). The tokens
//         `first` to `end` and the two of `stop` may come, in this order where logits are equal
//   io    calls of the run so far, tokens in `said` before it, a random number in [0, 1) for each call,
//         then from `said` on the text's last tokens, which the run goes on with
//   to    the run's tokens, in host memory
//   emb   [end - first][W] f16; a stop token has any row, nobody uses what comes after it
//   x     [W] the next call's residual, pos its position
// A token's logit is divided by `penalty`, or multiplied if it is negative, as often as it is among the
// last `window` ones of `said`. Of the `k` largest, those stay whose sum reaches `top_p`.
// Grid: 1.
// (what one lane writes there others read behind a barrier)
layout(buffer_reference, std430, buffer_reference_align = 4) workgroupcoherent buffer L1 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) workgroupcoherent buffer L4 { vec4 v[]; };
layout(local_size_x = 1024) in;
layout(constant_id = 0) const uint PER = 9;
layout(push_constant) uniform Pc {
    L1 l; U1 io; U1 to; H4 emb; V4 x; U1 pos;
    uint from; uint first; uint end; uint stop0; uint stop1; uint said; uint window; uint k;
    float temperature; float top_p; float penalty;
};
// a loop waits for each load it makes, so loads come some at once; more take registers, of which all
// lanes together have too few
const uint AT_ONCE = 8u;
// candidates at most: the k, and others behind them; and the k at most
const uint MOST = 512u, KEPT = 128u;
shared uint part[32], found, token;
shared uint last[128];
shared uint key[MOST + AT_ONCE], at[MOST + AT_ONCE];
shared uint best[KEPT], which[KEPT];
shared float weight[KEPT], sums[KEPT], total;

// the order of floats as that of numbers
uint number(float v) {
    uint b = floatBitsToUint(v);
    return (b >> 31u) != 0u ? ~b : b | 0x80000000u;
}
float value(uint b) { return uintBitsToFloat((b >> 31u) != 0u ? b & 0x7FFFFFFFu : ~b); }

// The tokens of the lane's vec4 number `j`, and their logits in that order; 0 for those that may not come.
uint token_at(uint j) { return from + (j * 1024u + LANE) * 4u; }
uvec4 numbers(uint j) {
    vec4 v = L4(l).v[token_at(j) / 4u];
    uvec4 t = uvec4(token_at(j)) + uvec4(0u, 1u, 2u, 3u), u;
    [[unroll]] for (uint e = 0u; e < 4u; e++) {
        bool may = t[e] >= first && t[e] < end || t[e] == stop0 || t[e] == stop1;
        u[e] = may ? number(v[e]) : 0u;
    }
    return u;
}

void main() {
    uint i = LANE, sl = gl_SubgroupInvocationID, call = io.v[0], n = io.v[1] + call, back = min(n, window);
    uint own = i < back ? io.v[said + n - back + i] : 0xFFFFFFFFu;
    if (i < 128u) { last[i] = own; }
    if (i == 0u) { found = 0u; }
    barrier();
    if (i < back) {
        // the first of equal tokens has the penalty of all
        precise float a = l.v[own];
        bool mine = true;
        [[dont_unroll]] for (uint t = 0u; t < back; t += AT_ONCE) {
            uint o[AT_ONCE];
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) { o[s] = last[t + s]; }
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) {
                if (o[s] == own) {
                    a = a < 0.0 ? a * penalty : a / penalty;
                    if (t + s < i) { mine = false; }
                }
            }
        }
        if (mine) { l.v[own] = a; }
    }
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    uint top = 0u;
    {
        uvec4 u[PER];
        [[unroll]] for (uint j = 0u; j < PER; j++) { u[j] = numbers(j); }
        [[unroll]] for (uint j = 0u; j < PER; j++) { top = max(top, max(max(u[j].x, u[j].y), max(u[j].z, u[j].w))); }
    }
    // the k-th largest of the lanes' largest ones, bit by bit: the k largest of all are not below it
    uint least = 0u;
    for (uint b = 0x80000000u; b != 0u; b >>= 1u) {
        uint c = subgroupBallotBitCount(subgroupBallot(top >= (least | b)));
        if (sl == 0u) { part[gl_SubgroupID] = c; }
        barrier();
        c = subgroupAdd(part[sl]);
        barrier();
        if (c >= k) { least |= b; }
    }
    uvec4 u[PER];
    [[unroll]] for (uint j = 0u; j < PER; j++) { u[j] = numbers(j); }
    [[unroll]] for (uint j = 0u; j < PER; j++) {
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            if (top >= least && u[j][e] != 0u && u[j][e] >= least) {
                uint t = token_at(j) + e, c = atomicAdd(found, 1u);
                if (c < MOST) {
                    key[c] = u[j][e];
                    at[c] = t == stop0 ? end - first : t == stop1 ? end - first + 1u : t - first;
                }
            }
        }
    }
    barrier();
    uint all = min(found, MOST);
    if (i < all) {
        uint r = 0u, mine = key[i], here = at[i];
        for (uint j = 0u; j < all; j += AT_ONCE) {
            uint a[AT_ONCE], b[AT_ONCE];
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) {
                a[s] = key[j + s];
                b[s] = at[j + s];
            }
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) {
                r += uint(j + s < all && (a[s] > mine || a[s] == mine && b[s] < here));
            }
        }
        if (r < k) {
            best[r] = mine;
            which[r] = here;
        }
    }
    barrier();
    all = min(all, k);
    if (i < KEPT) { weight[i] = i < all ? exp((value(best[i]) - value(best[0])) / temperature) : 0.0; }
    barrier();
    // the sums up to each one, in order
    if (i == 0u) {
        precise float some = 0.0;
        [[dont_unroll]] for (uint j = 0u; j < KEPT; j += AT_ONCE) {
            float a[AT_ONCE];
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) { a[s] = weight[j + s]; }
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) {
                some += a[s];
                sums[j + s] = some;
            }
        }
        total = some;
    }
    barrier();
    if (i < KEPT) {
        precise float share = weight[i] / total;
        weight[i] = share;
    }
    barrier();
    if (i == 0u) {
        precise float some = 0.0;
        uint kept = all, t = 0u;
        [[dont_unroll]] for (uint j = 0u; j < all && kept == all; j += AT_ONCE) {
            float a[AT_ONCE];
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) { a[s] = weight[j + s]; }
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) {
                some += a[s];
                if (some >= top_p) { kept = min(kept, j + s + 1u); }
            }
        }
        precise float draw = uintBitsToFloat(io.v[2u + call]) * sums[kept - 1u];
        [[dont_unroll]] for (uint j = 0u; j < kept; j += AT_ONCE) {
            [[unroll]] for (uint s = 0u; s < AT_ONCE; s++) { t += uint(j + s + 1u < kept && draw >= sums[j + s]); }
        }
        t = which[t];
        token = t;
        uint o = t < end - first ? first + t : t == end - first ? stop0 : stop1;
        io.v[said + n] = o;
        io.v[0] = call + 1u;
        to.v[call] = o;
        pos.v[0]++;
    }
    barrier();
    if (i < W4) { x.v[i] = vec4(emb.v[min(token, end - first - 1u) * W4 + i]); }
}
