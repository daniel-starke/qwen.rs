// GELU for the matrices of the vision towers: with ACT 1 the tanh form, else the exact one.
float gelu(float x) {
    if (ACT == 1u) {
        // (tanh is 1 long before its argument overflows)
        return 0.5 * x * (1.0 + tanh(clamp(0.7978845608 * (x + 0.044715 * x * x * x), -20.0, 20.0)));
    }
    // erf by Abramowitz and Stegun 7.1.26
    float a = abs(x) * 0.7071067812, t = 1.0 / (1.0 + 0.3275911 * a);
    float p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    // x (1 + erf) / 2; for x < 0 the small difference itself
    float q = 0.5 * p * exp(-a * a);
    return x < 0.0 ? x * q : x - x * q;
}
