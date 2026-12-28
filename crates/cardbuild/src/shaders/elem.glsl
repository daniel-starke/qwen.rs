#version 450
#include "common.glsl"
// What is done element by element, by OP. `n` rows of `k` values, element (t, i) is number
// t k + i; `p` and `q` are sizes of the operation.
// Grid: elements / 256.
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint OP = 0;
layout(push_constant) uniform Pc { F1 a; F1 b; F1 c; F1 d; uint n; uint k; uint p; uint q; };

void main() {
    uint at = GROUP * 256u + LANE;
    if (at >= n * k) { return; }
    uint t = at / k, i = at % k;
    switch (OP) {
    // a hyper-connection's inner values and its injection weights
    case 0u: c.v[at] = silu(a.v[at] / 4.0); break;
    case 1u: c.v[at] = 2.0 * sigmoid(a.v[at] / 4.0); break;
    // the mix of the 4 streams a by the weights b
    case 2u: {
        float s = 0.0;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            uint o = (t * 4u + j) * k + i;
            s += sigmoid(b.v[o]) * a.v[o] / 4.0;
        }
        c.v[at] = s;
        break;
    }
    // k = 4 w: the streams c += a [n][w] by the weights b [n][4]
    case 3u: c.v[at] += a.v[t * (k / 4u) + i % (k / 4u)] * b.v[t * 4u + i / (k / 4u)]; break;
    // silu(a) b, rows `p` apart
    case 4u: c.v[at] = silu(a.v[t * p + i]) * b.v[t * p + i]; break;
    // the rows b of a
    case 5u: c.v[at] = a.v[U1(uvec2(b)).v[t] * k + i]; break;
    // the rows b of c += d a
    case 6u: c.v[U1(uvec2(b)).v[t] * k + i] += d.v[t] * a.v[at]; break;
    // sigmoid(b) a, one b a row
    case 7u: c.v[at] = sigmoid(b.v[t]) * a.v[at]; break;
    // sigmoid(b) a, b in blocks of `p` every `q`
    case 8u: c.v[at] = a.v[at] * sigmoid(b.v[at / p * q + at % p]); break;
    case 9u: c.v[at] += a.v[at]; break;
    // a - b d, b d: codes b with a scale a row
    case 10u: c.v[at] = a.v[at] - b.v[at] * d.v[t]; break;
    case 11u: c.v[at] = b.v[at] * d.v[t]; break;
    // sqrt(d) a, d a row
    case 12u: c.v[at] = a.v[at] * sqrt(d.v[t]); break;
    // (a - b) d
    case 13u: c.v[at] = (a.v[at] - b.v[at]) * d.v[t]; break;
    // columns in the order b, those with b's highest bit zero
    case 14u: {
        uint o = U1(uvec2(b)).v[i];
        c.v[at] = (o >> 31u) != 0u ? 0.0 : a.v[t * k + o];
        break;
    }
    // and back
    case 15u: c.v[t * k + (U1(uvec2(b)).v[i] & 0x7fffffffu)] = a.v[at]; break;
    // transposed, rows `p` apart, zeros behind them
    case 16u: c.v[at] = i < p ? a.v[i * n + t] : 0.0; break;
    // codes as bytes, 4 an element
    case 17u: {
        uint v = 0u;
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            v |= (uint(int(a.v[4u * at + j])) & 255u) << (8u * j);
        }
        U1(uvec2(c)).v[at] = v;
        break;
    }
    // the nearest code from -p - 1 to p for the scale d of the row
    case 18u: c.v[at] = clamp(roundEven(a.v[at] / d.v[t]), -float(p) - 1.0, float(p)); break;
    case 19u: c.v[at] = 0.0; break;
    case 20u: c.v[at] = a.v[at] * b.v[at]; break;
    // a + the diagonal of b [k][k]
    case 21u: c.v[at] = a.v[at] + b.v[i * (k + 1u)]; break;
    // silu(b) a
    case 22u: c.v[at] = a.v[at] * silu(b.v[at]); break;
    // p tanh(a q), both floats
    case 23u: c.v[at] = uintBitsToFloat(p) * tanh(a.v[at] * uintBitsToFloat(q)); break;
    // the lower triangle of a [k][k], rows and columns in the reverse of the order b; the diagonal times p,
    // plus q, both floats, the others times p
    case 24u: {
        if (i > t) { c.v[at] = 0.0; break; }
        uint r = U1(uvec2(b)).v[k - 1u - t], o = U1(uvec2(b)).v[k - 1u - i];
        float v = a.v[max(r, o) * k + min(r, o)] * uintBitsToFloat(p);
        c.v[at] = i == t ? v + uintBitsToFloat(q) : v;
        break;
    }
    // columns `q` to `q + k` of a factor L of `p` rows, from row `q` on, the first k rows from b, the others
    // from a: as rows of c, both ways reversed, over the diagonal, whose squares go to d
    case 25u: {
        float w = b.v[i * (k + 1u)];
        uint o = p - 1u - q - i;
        if (t == i) { d.v[o] = w * w; }
        if (t > i) { c.v[o * p + p - 1u - q - t] = (t < k ? b.v[at] : a.v[at - k * k]) / w; }
        break;
    }
    // codes of 4 bits, 8 an element, from a byte each, the first lowest
    case 26u: {
        uvec2 v = uvec2(U1(uvec2(a)).v[2u * at], U1(uvec2(a)).v[2u * at + 1u]) & 0x0F0F0F0Fu;
        v = (v | v >> 4u) & 0x00FF00FFu;
        v = (v | v >> 8u) & 0x0000FFFFu;
        U1(uvec2(c)).v[at] = v.x | v.y << 16u;
        break;
    }
    // in f16, two an element
    case 27u: U1(uvec2(c)).v[at] = packHalf2x16(vec2(a.v[2u * at], a.v[2u * at + 1u])); break;
    }
}
