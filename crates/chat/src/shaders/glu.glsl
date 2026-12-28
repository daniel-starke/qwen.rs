// The SwiGLU silu(g) u of two results as f16, GLU_PART of it: a few of its values can be above f16's range, while
// all of them, transformed, are far below.
const float GLU_PART = 1.0 / 64.0;
float16_t glu(float16_t g, float16_t u) {
    float a = float(g);
    return float16_t(a / (1.0 + exp(-a)) * float(u) * GLU_PART);
}
