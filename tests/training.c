#include "brain.h"
#include "check.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define N 7
#define LOG "training_test.log"

static float inputs[N * 2];
static float targets[N];

static void fill_dataset(void)
{
    for (size_t i = 0; i < N; i++) {
        inputs[i * 2] = (float)i / N;
        inputs[i * 2 + 1] = 1.0f - (float)i / N;
        targets[i] = 0.5f * (inputs[i * 2] + 0.3f);
    }
}

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR}, {6, BRAIN_ACT_TANH}, {1, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 3);

    if (brain)
        brain_randomize(brain, 5);
    return brain;
}

static float train_with(brain_t *brain, size_t epochs, size_t batch, int threads)
{
    brain_dataset_t data = {inputs, targets, N, 2, 1};
    brain_train_cfg_t cfg = {
        .epochs = epochs,
        .batch_size = batch,
        .learning_rate = 0.1f,
        .max_threads = threads,
    };
    float loss = -1.0f;

    expect(brain_train(brain, &data, &cfg, &loss) == 0, "train succeeds");
    return loss;
}

static float max_diff(brain_t *a, brain_t *b)
{
    float out_a;
    float out_b;
    float worst = 0.0f;

    for (size_t i = 0; i < N; i++) {
        brain_predict(a, inputs + i * 2, &out_a);
        brain_predict(b, inputs + i * 2, &out_b);
        worst = fmaxf(worst, fabsf(out_a - out_b));
    }
    return worst;
}

static float run(size_t epochs, size_t batch, int threads, brain_t **keep)
{
    brain_t *brain = make_brain();
    float loss = train_with(brain, epochs, batch, threads);

    if (keep)
        *keep = brain;
    else
        brain_free(brain);
    return loss;
}

static void check_determinism(void)
{
    brain_t *a;
    brain_t *b;

    run(30, N, 3, &a);
    run(30, N, 3, &b);
    expect(max_diff(a, b) == 0.0f, "same seed and config, same weights");
    brain_free(a);
    brain_free(b);
}

static void check_threads_match_single(void)
{
    brain_t *single;
    brain_t *multi;

    run(30, N, 1, &single);
    run(30, N, 4, &multi);
    expect(max_diff(single, multi) < 1e-3f, "4 threads match 1 thread");
    brain_free(single);
    brain_free(multi);
}

static void check_batch_defaults(void)
{
    brain_t *full;
    brain_t *zero;
    brain_t *big;

    run(20, N, 1, &full);
    run(20, 0, 1, &zero);
    run(20, 1000, 1, &big);
    expect(max_diff(full, zero) == 0.0f, "batch_size 0 means full batch");
    expect(max_diff(full, big) == 0.0f, "oversized batch means full batch");
    brain_free(full);
    brain_free(zero);
    brain_free(big);
}

static void check_odd_splits(void)
{
    float early = run(1, 3, 8, NULL);
    float late = run(300, 3, 8, NULL);

    expect(isfinite(late), "loss stays finite");
    expect(late < early, "loss decreases with 7 samples, batch 3, 8 threads");
    expect(run(5, 1, 0, NULL) >= 0.0f, "max_threads 0 falls back to 1");
    expect(run(5, 1, -3, NULL) >= 0.0f, "negative max_threads falls back to 1");
}

static void check_no_learning_without_rate(void)
{
    brain_dataset_t data = {inputs, targets, N, 2, 1};
    brain_train_cfg_t cfg = {.epochs = 10, .batch_size = 2, .learning_rate = 0.0f};
    brain_t *trained = make_brain();
    brain_t *fresh = make_brain();

    expect(brain_train(trained, &data, &cfg, NULL) == 0, "train at rate 0");
    expect(max_diff(trained, fresh) == 0.0f, "rate 0 leaves weights untouched");
    brain_free(trained);
    brain_free(fresh);
}

static void check_linear_regression(void)
{
    float xs[9];
    float ys[9];
    float out;
    brain_layer_spec_t specs[] = {{1, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    const float probe = 3.0f;
    brain_dataset_t data = {xs, ys, 9, 1, 1};
    brain_train_cfg_t cfg = {.epochs = 800, .learning_rate = 0.05f};

    for (size_t i = 0; i < 9; i++) {
        xs[i] = -2.0f + 0.5f * (float)i;
        ys[i] = 2.0f * xs[i] + 1.0f;
    }
    expect(brain_train(brain, &data, &cfg, NULL) == 0, "regression trains");
    brain_predict(brain, &probe, &out);
    expect(fabsf(out - 7.0f) < 0.05f, "learns y = 2x + 1");
    brain_free(brain);
}

static int count_lines(void)
{
    FILE *f = fopen(LOG, "r");
    int lines = 0;
    int c;

    if (!f)
        return -1;
    while ((c = fgetc(f)) != EOF)
        lines += c == '\n';
    fclose(f);
    return lines;
}

static void check_log(void)
{
    brain_dataset_t data = {inputs, targets, N, 2, 1};
    brain_train_cfg_t cfg = {
        .epochs = 5, .batch_size = N, .learning_rate = 0.1f, .log_path = LOG};
    brain_t *brain = make_brain();

    remove(LOG);
    expect(brain_train(brain, &data, &cfg, NULL) == 0, "train with log");
    expect(count_lines() == 5, "one log line per epoch");
    expect(brain_train(brain, &data, &cfg, NULL) == 0, "train with log again");
    expect(count_lines() == 10, "log is appended, not truncated");
    cfg.log_path = "/nonexistent-dir/x.log";
    expect(brain_train(brain, &data, &cfg, NULL) == -1, "reject unopenable log");
    remove(LOG);
    brain_free(brain);
}

static void check_invalid_arguments(void)
{
    brain_dataset_t good = {inputs, targets, N, 2, 1};
    brain_train_cfg_t cfg = {.epochs = 1};
    brain_dataset_t no_inputs = {NULL, targets, N, 2, 1};
    brain_dataset_t no_targets = {inputs, NULL, N, 2, 1};
    brain_dataset_t empty = {inputs, targets, 0, 2, 1};
    brain_dataset_t bad_in = {inputs, targets, N, 3, 1};
    brain_dataset_t bad_out = {inputs, targets, N, 2, 2};
    brain_t *brain = make_brain();

    expect(brain_train(NULL, &good, &cfg, NULL) == -1, "reject NULL brain");
    expect(brain_train(brain, NULL, &cfg, NULL) == -1, "reject NULL dataset");
    expect(brain_train(brain, &good, NULL, NULL) == -1, "reject NULL cfg");
    expect(brain_train(brain, &no_inputs, &cfg, NULL) == -1, "reject NULL inputs");
    expect(brain_train(brain, &no_targets, &cfg, NULL) == -1, "reject NULL targets");
    expect(brain_train(brain, &empty, &cfg, NULL) == -1, "reject empty dataset");
    expect(brain_train(brain, &bad_in, &cfg, NULL) == -1, "reject input_dim mismatch");
    expect(brain_train(brain, &bad_out, &cfg, NULL) == -1, "reject output_dim mismatch");
    brain_free(brain);
}

static void check_create_bounds(void)
{
    brain_layer_spec_t bad_act[] = {{2, BRAIN_ACT_LINEAR}, {2, (brain_activation_t)42}};
    brain_layer_spec_t huge[] = {{2, BRAIN_ACT_LINEAR}, {1u << 20, BRAIN_ACT_RELU}};
    brain_layer_spec_t ok[] = {{2, BRAIN_ACT_LINEAR}, {2, BRAIN_ACT_RELU}};
    brain_t *brain;

    expect(brain_create(NULL, 3) == NULL, "reject NULL specs");
    expect(brain_create(ok, 0) == NULL, "reject zero specs");
    expect(brain_create(bad_act, 2) == NULL, "reject unknown activation");
    expect(brain_create(huge, 2) == NULL, "reject oversized layer");
    brain = brain_create(ok, 2);
    expect(brain != NULL, "minimal network is valid");
    brain_free(brain);
}

int main(void)
{
    fill_dataset();
    check_determinism();
    check_threads_match_single();
    check_batch_defaults();
    check_odd_splits();
    check_no_learning_without_rate();
    check_linear_regression();
    check_log();
    check_invalid_arguments();
    check_create_bounds();
    return finish("training");
}
