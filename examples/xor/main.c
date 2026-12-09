#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include <stdio.h>

static int fail(const char *what)
{
    fprintf(stderr, "%s failed: %s\n", what, brain_last_error());
    return 1;
}

int main(void)
{
    const float inputs[] = {0, 0, 0, 1, 1, 0, 1, 1};
    const float targets[] = {0, 1, 1, 0};
    brain_layer_spec_t specs[] = {
        {.size = 2, .activation = BRAIN_ACT_LINEAR},
        {.size = 8, .activation = BRAIN_ACT_TANH},
        {.size = 1, .activation = BRAIN_ACT_SIGMOID},
    };
    brain_dataset_t data = {
        .inputs = inputs,
        .targets = targets,
        .nb_samples = 4,
        .input_dim = 2,
        .output_dim = 1,
    };
    brain_train_cfg_t cfg = {
        .epochs = 4000,
        .batch_size = 4,
        .learning_rate = 0.5f,
        .max_threads = 1,
    };
    brain_t *brain = brain_create(specs, 3);
    brain_t *loaded;
    float loss;
    float out;

    if (!brain)
        return fail("brain_create");
    brain_randomize(brain, 7);
    if (brain_train(brain, &data, &cfg, &loss) != 0)
        return fail("brain_train");
    printf("final loss: %f\n", loss);
    for (size_t i = 0; i < data.nb_samples; i++) {
        brain_predict(brain, inputs + i * 2, &out);
        printf("%.0f XOR %.0f = %.4f (expected %.0f)\n", inputs[i * 2],
            inputs[i * 2 + 1], out, targets[i]);
    }
    if (brain_save(brain, "xor.brain") != 0)
        return fail("brain_save");
    loaded = brain_load("xor.brain");
    if (!loaded)
        return fail("brain_load");
    brain_predict(loaded, inputs + 2, &out);
    printf("reloaded from xor.brain: 0 XOR 1 = %.4f\n", out);
    brain_free(loaded);
    brain_free(brain);
    return 0;
}
