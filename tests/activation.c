#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

static float apply(brain_activation_t act, float z)
{
    float a;

    brain_act_apply(act, &z, &a, 1);
    return a;
}

static float slope(brain_activation_t act, float z)
{
    float a = apply(act, z);
    float delta = 1.0f;

    brain_act_grad(act, &z, &a, &delta, 1);
    return delta;
}

static void test_linear(void)
{
    CHECK(apply(BRAIN_ACT_LINEAR, -3.5f) == -3.5f);
    CHECK(slope(BRAIN_ACT_LINEAR, 2.0f) == 1.0f);
}

static void test_sigmoid(void)
{
    CHECK(fabsf(apply(BRAIN_ACT_SIGMOID, 0.0f) - 0.5f) < 1e-6f);
    CHECK(fabsf(slope(BRAIN_ACT_SIGMOID, 0.0f) - 0.25f) < 1e-6f);
    CHECK(apply(BRAIN_ACT_SIGMOID, 100.0f) == 1.0f);
    CHECK(apply(BRAIN_ACT_SIGMOID, -100.0f) == 0.0f);
}

static void test_relu(void)
{
    CHECK(apply(BRAIN_ACT_RELU, -3.0f) == 0.0f);
    CHECK(apply(BRAIN_ACT_RELU, 2.0f) == 2.0f);
    CHECK(slope(BRAIN_ACT_RELU, -1.0f) == 0.0f);
    CHECK(slope(BRAIN_ACT_RELU, 1.0f) == 1.0f);
}

static void test_leaky_relu(void)
{
    CHECK(fabsf(apply(BRAIN_ACT_LEAKY_RELU, -2.0f) + 0.02f) < 1e-6f);
    CHECK(apply(BRAIN_ACT_LEAKY_RELU, 2.0f) == 2.0f);
    CHECK(fabsf(slope(BRAIN_ACT_LEAKY_RELU, -1.0f) - 0.01f) < 1e-6f);
    CHECK(slope(BRAIN_ACT_LEAKY_RELU, 1.0f) == 1.0f);
}

static void test_tanh(void)
{
    CHECK(apply(BRAIN_ACT_TANH, 0.0f) == 0.0f);
    CHECK(fabsf(apply(BRAIN_ACT_TANH, 1.0f) - tanhf(1.0f)) < 1e-6f);
    CHECK(fabsf(slope(BRAIN_ACT_TANH, 0.0f) - 1.0f) < 1e-6f);
}

static void test_slopes_match_finite_differences(void)
{
    const brain_activation_t acts[] = {
        BRAIN_ACT_LINEAR, BRAIN_ACT_SIGMOID, BRAIN_ACT_RELU,
        BRAIN_ACT_LEAKY_RELU, BRAIN_ACT_TANH};
    const float points[] = {-2.0f, -0.5f, 0.3f, 1.7f};
    const float h = 1e-3f;

    for (size_t a = 0; a < sizeof(acts) / sizeof(acts[0]); a++)
        for (size_t p = 0; p < sizeof(points) / sizeof(points[0]); p++) {
            float numeric = (apply(acts[a], points[p] + h) -
                                apply(acts[a], points[p] - h)) / (2.0f * h);
            CHECK(fabsf(slope(acts[a], points[p]) - numeric) < 1e-3f);
        }
}

int main(void)
{
    test_linear();
    test_sigmoid();
    test_relu();
    test_leaky_relu();
    test_tanh();
    test_slopes_match_finite_differences();
    return finish("activation");
}
