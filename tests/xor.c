#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

#define COPIES 256
#define ROWS (COPIES * 4)

static const float INPUTS[] = {0, 0, 0, 1, 1, 0, 1, 1};
static const float TARGETS[] = {0, 1, 1, 0};
static float copy_inputs[ROWS * 2];
static float copy_targets[ROWS];

static brain_t *make_brain(size_t hidden)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR},
        {hidden, BRAIN_ACT_TANH},
        {1, BRAIN_ACT_SIGMOID},
    };
    brain_t *brain = brain_create(specs, 3);

    brain_randomize(brain, 7);
    return brain;
}

static int answers_xor(brain_t *brain, const float *in, const float *target,
    size_t rows)
{
    float out = 0.0f;

    for (size_t i = 0; i < rows; i++) {
        brain_predict(brain, in + i * 2, &out);
        if (fabsf(out - target[i]) > 0.2f)
            return 0;
    }
    return 1;
}

static void fill_copies(void)
{
    for (size_t i = 0; i < ROWS; i++) {
        copy_inputs[i * 2] = INPUTS[(i % 4) * 2];
        copy_inputs[i * 2 + 1] = INPUTS[(i % 4) * 2 + 1];
        copy_targets[i] = TARGETS[i % 4];
    }
}

static void test_learns_xor_full_batch(void)
{
    brain_dataset_t data = {INPUTS, TARGETS, 4, 2, 1};
    brain_train_cfg_t cfg = {.epochs = 4000, .batch_size = 4, .learning_rate = 0.5f};
    brain_t *brain = make_brain(8);
    float loss = 1.0f;

    CHECK(brain_train(brain, &data, &cfg, &loss) == 0);
    CHECK(loss < 0.01f);
    CHECK(answers_xor(brain, INPUTS, TARGETS, 4));
    brain_free(brain);
}

static void test_learns_xor_one_sample_at_a_time(void)
{
    brain_dataset_t data = {INPUTS, TARGETS, 4, 2, 1};
    brain_train_cfg_t cfg = {.epochs = 2000, .batch_size = 1, .learning_rate = 0.3f};
    brain_t *brain = make_brain(8);

    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    CHECK(answers_xor(brain, INPUTS, TARGETS, 4));
    brain_free(brain);
}

static void test_learns_xor_on_many_rows_with_threads(void)
{
    brain_dataset_t data = {copy_inputs, copy_targets, ROWS, 2, 1};
    brain_train_cfg_t cfg = {
        .epochs = 2000, .batch_size = 0, .learning_rate = 0.5f, .max_threads = 4};
    brain_t *brain = make_brain(16);
    float loss = 1.0f;

    fill_copies();
    CHECK(brain_train(brain, &data, &cfg, &loss) == 0);
    CHECK(loss < 0.01f);
    CHECK(answers_xor(brain, INPUTS, TARGETS, 4));
    brain_free(brain);
}

int main(void)
{
    test_learns_xor_full_batch();
    test_learns_xor_one_sample_at_a_time();
    test_learns_xor_on_many_rows_with_threads();
    return finish("xor");
}
