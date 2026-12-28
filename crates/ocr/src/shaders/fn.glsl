// The activations of the layout model.
#define RELU 1u
#define SILU 2u
#define GELU 3u
vec4 fn(vec4 x, const uint act) {
    if (act == RELU) { return max(x, 0.0); }
    if (act == SILU) { return x / (1.0 + exp(-x)); }
    if (act == GELU) {
        // erf by Abramowitz and Stegun 7.1.26; for x < 0 the small difference itself
        vec4 a = abs(x) * 0.7071067812, t = 1.0 / (1.0 + 0.3275911 * a);
        vec4 p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        vec4 q = 0.5 * p * exp(-a * a);
        return mix(x - x * q, x * q, lessThan(x, vec4(0.0)));
    }
    return x;
}
