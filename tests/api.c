#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <string.h>

static const brain_layer_spec_t NET[] = {
    {3, BRAIN_ACT_LINEAR},
    {6, BRAIN_ACT_TANH},
    {2, BRAIN_ACT_SIGMOID},
};

static const float INPUT[] = {0.1f, -0.4f, 0.9f};

static void predict_with_seed(brain_t *brain, uint32_t seed, float *out)
{
    brain_randomize(brain, seed);
    brain_predict(brain, INPUT, out);
}

static void test_create_rejects_null_and_short_specs(void)
{
    brain_layer_spec_t one[] = {{2, BRAIN_ACT_LINEAR}};

    CHECK(brain_create(NULL, 2) == NULL);
    CHECK(brain_create(NET, 0) == NULL);
    CHECK(brain_create(one, 1) == NULL);
}

static void test_create_rejects_zero_size(void)
{
    brain_layer_spec_t zero_out[] = {{2, BRAIN_ACT_LINEAR}, {0, BRAIN_ACT_RELU}};
    brain_layer_spec_t zero_in[] = {{0, BRAIN_ACT_LINEAR}, {2, BRAIN_ACT_RELU}};

    CHECK(brain_create(zero_out, 2) == NULL);
    CHECK(brain_create(zero_in, 2) == NULL);
}

static void test_create_rejects_bad_activation(void)
{
    brain_layer_spec_t bad[] = {
        {2, BRAIN_ACT_LINEAR}, {2, (brain_activation_t)42}};

    CHECK(brain_create(bad, 2) == NULL);
}

static void test_create_rejects_size_above_limit(void)
{
    brain_layer_spec_t too_big[] = {
        {2, BRAIN_ACT_LINEAR}, {65537, BRAIN_ACT_RELU}};

    CHECK(brain_create(too_big, 2) == NULL);
}

static void test_create_accepts_size_limit(void)
{
    brain_layer_spec_t edge[] = {
        {2, BRAIN_ACT_LINEAR}, {65536, BRAIN_ACT_RELU}};
    brain_t *brain = brain_create(edge, 2);

    CHECK(brain != NULL && brain_output_dim(brain) == 65536);
    brain_free(brain);
}

static void test_create_caps_layers_at_1024(void)
{
    static brain_layer_spec_t many[1026];
    brain_t *brain;

    for (size_t i = 0; i < 1026; i++)
        many[i] = (brain_layer_spec_t){1, BRAIN_ACT_RELU};
    CHECK(brain_create(many, 1026) == NULL);
    brain = brain_create(many, 1025);
    CHECK(brain != NULL);
    brain_free(brain);
}

static void test_create_ignores_the_input_activation(void)
{
    brain_layer_spec_t specs[] = {
        {2, (brain_activation_t)42}, {2, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);

    CHECK(brain != NULL);
    brain_free(brain);
}

static void test_free_null_is_safe(void)
{
    brain_free(NULL);
}

static void test_randomize_zeroes_the_biases(void)
{
    brain_t *brain = brain_create(NET, 3);
    const float zeros[] = {0.0f, 0.0f, 0.0f};
    float out[2];

    brain_randomize(brain, 5);
    brain_predict(brain, zeros, out);
    CHECK(out[0] == 0.5f && out[1] == 0.5f);
    brain_free(brain);
}

static void test_predict_writes_only_output_dim(void)
{
    brain_t *brain = brain_create(NET, 3);
    float out[4] = {9.0f, 9.0f, 9.0f, 9.0f};

    brain_randomize(brain, 5);
    brain_predict(brain, INPUT, out);
    CHECK(out[2] == 9.0f && out[3] == 9.0f);
    CHECK(out[0] > 0.0f && out[0] < 1.0f);
    CHECK(out[1] > 0.0f && out[1] < 1.0f);
    brain_free(brain);
}

static void test_null_arguments_are_ignored(void)
{
    brain_t *brain = brain_create(NET, 3);
    float out[2] = {9.0f, 9.0f};

    brain_randomize(NULL, 1);
    brain_predict(NULL, INPUT, out);
    brain_predict(brain, NULL, out);
    brain_predict(brain, INPUT, NULL);
    CHECK(out[0] == 9.0f && out[1] == 9.0f);
    brain_free(brain);
}

static void test_dimensions_follow_the_specs(void)
{
    brain_t *brain = brain_create(NET, 3);

    CHECK(brain_input_dim(brain) == 3);
    CHECK(brain_output_dim(brain) == 2);
    CHECK(brain_input_dim(NULL) == 0 && brain_output_dim(NULL) == 0);
    brain_free(brain);
}

static void test_randomize_same_seed_same_predictions(void)
{
    brain_t *a = brain_create(NET, 3);
    brain_t *b = brain_create(NET, 3);
    float out_a[2];
    float out_b[2];

    predict_with_seed(a, 1234, out_a);
    predict_with_seed(b, 1234, out_b);
    CHECK(memcmp(out_a, out_b, sizeof(out_a)) == 0);
    brain_free(a);
    brain_free(b);
}

static void test_randomize_different_seeds_differ(void)
{
    brain_t *brain = brain_create(NET, 3);
    float out_a[2];
    float out_b[2];

    predict_with_seed(brain, 1234, out_a);
    predict_with_seed(brain, 99, out_b);
    CHECK(memcmp(out_a, out_b, sizeof(out_a)) != 0);
    brain_free(brain);
}

static void test_predict_is_repeatable(void)
{
    brain_t *brain = brain_create(NET, 3);
    float out_a[2];
    float out_b[2];

    brain_randomize(brain, 7);
    brain_predict(brain, INPUT, out_a);
    brain_predict(brain, INPUT, out_b);
    CHECK(memcmp(out_a, out_b, sizeof(out_a)) == 0);
    brain_free(brain);
}

int main(void)
{
    test_create_rejects_null_and_short_specs();
    test_create_rejects_zero_size();
    test_create_rejects_bad_activation();
    test_create_rejects_size_above_limit();
    test_create_accepts_size_limit();
    test_create_caps_layers_at_1024();
    test_create_ignores_the_input_activation();
    test_free_null_is_safe();
    test_dimensions_follow_the_specs();
    test_randomize_same_seed_same_predictions();
    test_randomize_different_seeds_differ();
    test_randomize_zeroes_the_biases();
    test_predict_is_repeatable();
    test_predict_writes_only_output_dim();
    test_null_arguments_are_ignored();
    return finish("api");
}
