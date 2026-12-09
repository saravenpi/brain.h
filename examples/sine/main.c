#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include <math.h>
#include <stdio.h>

#define NB_SAMPLES 256

static float inputs[NB_SAMPLES];
static float targets[NB_SAMPLES];

static void fill_dataset(void)
{
    for (size_t i = 0; i < NB_SAMPLES; i++) {
        inputs[i] = -(float)M_PI + 2.0f * (float)M_PI * (float)i / (NB_SAMPLES - 1);
        targets[i] = sinf(inputs[i]);
    }
}

static float rmse(brain_t *brain)
{
    double sum = 0.0;
    float out;

    for (size_t i = 0; i < NB_SAMPLES; i++) {
        brain_predict(brain, inputs + i, &out);
        sum += (double)(out - targets[i]) * (double)(out - targets[i]);
    }
    return (float)sqrt(sum / NB_SAMPLES);
}

int main(void)
{
    brain_layer_spec_t specs[] = {
        {.size = 1, .activation = BRAIN_ACT_LINEAR},
        {.size = 16, .activation = BRAIN_ACT_TANH},
        {.size = 16, .activation = BRAIN_ACT_TANH},
        {.size = 1, .activation = BRAIN_ACT_LINEAR},
    };
    brain_dataset_t data = {
        .inputs = inputs,
        .targets = targets,
        .nb_samples = NB_SAMPLES,
        .input_dim = 1,
        .output_dim = 1,
    };
    brain_train_cfg_t cfg = {
        .epochs = 300,
        .batch_size = 32,
        .learning_rate = 0.01f,
        .optimizer = BRAIN_OPT_ADAM,
        .lr_decay = 0.99f,
        .max_threads = 4,
        .log_path = "sine.log",
    };
    brain_t *brain = brain_create(specs, 4);
    float out;

    if (!brain)
        return 1;
    fill_dataset();
    brain_randomize(brain, 3);
    printf("rmse before training: %f\n", rmse(brain));
    if (brain_train(brain, &data, &cfg, NULL) != 0) {
        fprintf(stderr, "training failed: %s\n", brain_last_error());
        return 1;
    }
    printf("rmse after training:  %f (loss per epoch in sine.log)\n", rmse(brain));
    for (float x = -3.0f; x <= 3.0f; x += 1.0f) {
        brain_predict(brain, &x, &out);
        printf("sin(%+.1f) = %+.4f, brain says %+.4f\n", x, sinf(x), out);
    }
    brain_free(brain);
    return 0;
}
