#include "brain.h"
#include "check.h"
#include <math.h>
#include <string.h>

static const float INPUTS[] = {0, 0, 0, 1, 1, 0, 1, 1};
static const float TARGETS[] = {0, 1, 1, 0};

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {.size = 2, .activation = BRAIN_ACT_LINEAR},
        {.size = 8, .activation = BRAIN_ACT_TANH},
        {.size = 1, .activation = BRAIN_ACT_SIGMOID},
    };
    brain_t *brain = brain_create(specs, 3);

    if (brain)
        brain_randomize(brain, 7);
    return brain;
}

static int solves_xor(brain_t *brain)
{
    float out;

    for (size_t i = 0; i < 4; i++) {
        brain_predict(brain, INPUTS + i * 2, &out);
        if (fabsf(out - TARGETS[i]) > 0.2f)
            return 0;
    }
    return 1;
}

static void check_training(int threads, const char *label)
{
    brain_dataset_t data = {INPUTS, TARGETS, 4, 2, 1};
    brain_train_cfg_t cfg = {
        .epochs = 4000,
        .batch_size = 4,
        .learning_rate = 0.5f,
        .max_threads = threads,
    };
    brain_t *brain = make_brain();
    float loss = 1.0f;

    expect(brain != NULL, "create");
    if (!brain)
        return;
    expect(brain_train(brain, &data, &cfg, &loss) == 0, label);
    expect(loss < 0.01f, label);
    expect(solves_xor(brain), label);
    brain_free(brain);
}

static void check_roundtrip(void)
{
    brain_dataset_t data = {INPUTS, TARGETS, 4, 2, 1};
    brain_train_cfg_t cfg = {.epochs = 200, .batch_size = 4, .learning_rate = 0.5f};
    brain_t *a = make_brain();
    brain_t *b;
    float out_a;
    float out_b;

    brain_train(a, &data, &cfg, NULL);
    expect(brain_save(a, "xor_test.brain") == 0, "save");
    b = brain_load("xor_test.brain");
    expect(b != NULL, "load");
    if (b) {
        brain_predict(a, INPUTS + 2, &out_a);
        brain_predict(b, INPUTS + 2, &out_b);
        expect(memcmp(&out_a, &out_b, sizeof(float)) == 0, "roundtrip output");
        brain_free(b);
    }
    remove("xor_test.brain");
    brain_free(a);
}

static void check_invalid(void)
{
    brain_layer_spec_t one[] = {{.size = 2, .activation = BRAIN_ACT_LINEAR}};
    brain_layer_spec_t zero[] = {{2, BRAIN_ACT_LINEAR}, {0, BRAIN_ACT_RELU}};
    brain_dataset_t bad = {INPUTS, TARGETS, 4, 3, 1};
    brain_train_cfg_t cfg = {.epochs = 1};
    brain_t *brain = make_brain();

    expect(brain_create(one, 1) == NULL, "reject one layer");
    expect(brain_create(zero, 2) == NULL, "reject empty layer");
    expect(brain_load("missing.brain") == NULL, "load missing file");
    expect(brain_train(brain, &bad, &cfg, NULL) == -1, "reject dim mismatch");
    brain_free(brain);
}

int main(void)
{
    check_training(1, "train 1 thread");
    check_training(4, "train 4 threads");
    check_roundtrip();
    check_invalid();
    return finish("xor");
}
