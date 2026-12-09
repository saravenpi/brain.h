#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

#define N 64
#define IN 4
#define THREADS 4

static float inputs[N * IN];
static float targets[N];
static char log_path[256];
static brain_dataset_t DATA = {inputs, targets, N, IN, 1};

static void fill_dataset(void)
{
    for (size_t i = 0; i < N; i++) {
        for (size_t k = 0; k < IN; k++)
            inputs[i * IN + k] = sinf((float)(i * IN + k));
        targets[i] = 0.5f + 0.4f * inputs[i * IN] * inputs[i * IN + 1];
    }
}

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {IN, BRAIN_ACT_LINEAR},
        {32, BRAIN_ACT_TANH},
        {32, BRAIN_ACT_TANH},
        {1, BRAIN_ACT_SIGMOID},
    };
    brain_t *brain = brain_create(specs, 4);

    brain_randomize(brain, 5);
    return brain;
}

static brain_t *trained(size_t epochs, size_t batch, int threads, float *loss)
{
    brain_train_cfg_t cfg = {
        .epochs = epochs,
        .batch_size = batch,
        .learning_rate = 0.1f,
        .max_threads = threads,
    };
    brain_t *brain = make_brain();

    CHECK(brain_train(brain, &DATA, &cfg, loss) == 0);
    return brain;
}

static float loss_after(size_t epochs, size_t batch, int threads)
{
    float loss = -1.0f;

    brain_free(trained(epochs, batch, threads, &loss));
    return loss;
}

static float max_diff(brain_t *a, brain_t *b)
{
    float out_a = 0.0f;
    float out_b = 0.0f;
    float worst = 0.0f;

    for (size_t i = 0; i < N; i++) {
        brain_predict(a, inputs + i * IN, &out_a);
        brain_predict(b, inputs + i * IN, &out_b);
        worst = fmaxf(worst, fabsf(out_a - out_b));
    }
    return worst;
}

static void test_big_net_uses_several_threads(void)
{
    brain_t *brain = make_brain();

    CHECK(brain_threads_for(brain, N, THREADS) == THREADS);
    brain_free(brain);
}

static void test_loss_falls_on_one_thread(void)
{
    float early = loss_after(1, N, 1);
    float late = loss_after(200, N, 1);

    CHECK(isfinite(late) && late < early * 0.5f);
}

static void test_loss_falls_on_four_threads(void)
{
    float early = loss_after(1, N, THREADS);
    float late = loss_after(200, N, THREADS);

    CHECK(isfinite(late) && late < early * 0.5f);
}

static void test_one_and_four_threads_agree(void)
{
    float single = loss_after(100, N, 1);
    float multi = loss_after(100, N, THREADS);

    CHECK(isfinite(single) && isfinite(multi));
    CHECK(fabsf(multi - single) <= 1e-3f * single);
}

static void test_same_threads_same_weights(void)
{
    brain_t *a = trained(30, N, THREADS, NULL);
    brain_t *b = trained(30, N, THREADS, NULL);

    CHECK(max_diff(a, b) == 0.0f);
    brain_free(a);
    brain_free(b);
}

static void test_uneven_batches_still_learn(void)
{
    float early = loss_after(1, 30, THREADS);
    float late = loss_after(100, 30, THREADS);

    CHECK(isfinite(late) && late < early);
}

static void test_batch_zero_or_too_big_is_full_batch(void)
{
    brain_t *full = trained(20, N, 1, NULL);
    brain_t *zero = trained(20, 0, 1, NULL);
    brain_t *big = trained(20, 10 * N, 1, NULL);

    CHECK(max_diff(full, zero) == 0.0f);
    CHECK(max_diff(full, big) == 0.0f);
    brain_free(full);
    brain_free(zero);
    brain_free(big);
}

static void test_max_threads_below_one_runs_on_one_thread(void)
{
    brain_t *single = trained(30, N, 1, NULL);
    brain_t *zero = trained(30, N, 0, NULL);
    brain_t *negative = trained(30, N, -3, NULL);

    CHECK(max_diff(single, zero) == 0.0f);
    CHECK(max_diff(single, negative) == 0.0f);
    brain_free(single);
    brain_free(zero);
    brain_free(negative);
}

static void test_huge_max_threads_is_bounded(void)
{
    brain_t *capped = trained(30, N, 1 << 30, NULL);
    brain_t *four = trained(30, N, THREADS, NULL);

    CHECK(capped != NULL);
    CHECK(isfinite(max_diff(capped, four)));
    brain_free(capped);
    brain_free(four);
}

static void test_zero_epochs_leaves_weights_alone(void)
{
    brain_train_cfg_t cfg = {.epochs = 0, .batch_size = N, .learning_rate = 0.1f};
    brain_t *brain = make_brain();
    brain_t *reference = make_brain();
    float loss = -1.0f;

    CHECK(brain_train(brain, &DATA, &cfg, &loss) == 0);
    CHECK(loss == 0.0f);
    CHECK(max_diff(brain, reference) == 0.0f);
    brain_free(brain);
    brain_free(reference);
}

static void test_learns_a_known_line(void)
{
    float xs[9];
    float ys[9];
    float out = 0.0f;
    const float probe = 3.0f;
    const float low = -2.0f;
    brain_layer_spec_t specs[] = {{1, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    brain_dataset_t data = {xs, ys, 9, 1, 1};
    brain_train_cfg_t cfg = {.epochs = 800, .learning_rate = 0.05f};

    brain_randomize(brain, 3);
    for (size_t i = 0; i < 9; i++) {
        xs[i] = -2.0f + 0.5f * (float)i;
        ys[i] = 2.0f * xs[i] + 1.0f;
    }
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    brain_predict(brain, &probe, &out);
    CHECK(fabsf(out - 7.0f) < 0.05f);
    brain_predict(brain, &low, &out);
    CHECK(fabsf(out + 3.0f) < 0.05f);
    brain_free(brain);
}

static int count_lines(void)
{
    FILE *f = fopen(log_path, "r");
    int lines = 0;
    int c;

    if (!f)
        return -1;
    while ((c = fgetc(f)) != EOF)
        lines += c == '\n';
    fclose(f);
    return lines;
}

static void test_log_gets_one_line_per_epoch(void)
{
    brain_train_cfg_t cfg = {
        .epochs = 5, .batch_size = N, .learning_rate = 0.1f,
        .log_path = log_path};
    brain_t *brain = make_brain();

    remove(log_path);
    CHECK(brain_train(brain, &DATA, &cfg, NULL) == 0);
    CHECK(count_lines() == 5);
    CHECK(brain_train(brain, &DATA, &cfg, NULL) == 0);
    CHECK(count_lines() == 10);
    remove(log_path);
    brain_free(brain);
}

static void test_train_rejects_null_and_empty_inputs(void)
{
    brain_train_cfg_t cfg = {.epochs = 1};
    brain_dataset_t no_inputs = {NULL, targets, N, IN, 1};
    brain_dataset_t no_targets = {inputs, NULL, N, IN, 1};
    brain_dataset_t empty = {inputs, targets, 0, IN, 1};
    brain_t *brain = make_brain();

    CHECK(brain_train(NULL, &DATA, &cfg, NULL) == -1);
    CHECK(brain_train(brain, NULL, &cfg, NULL) == -1);
    CHECK(brain_train(brain, &DATA, NULL, NULL) == -1);
    CHECK(brain_train(brain, &no_inputs, &cfg, NULL) == -1);
    CHECK(brain_train(brain, &no_targets, &cfg, NULL) == -1);
    CHECK(brain_train(brain, &empty, &cfg, NULL) == -1);
    brain_free(brain);
}

static void test_train_rejects_mismatched_dimensions(void)
{
    brain_train_cfg_t cfg = {.epochs = 1};
    brain_dataset_t bad_in = {inputs, targets, N, IN + 1, 1};
    brain_dataset_t bad_out = {inputs, targets, N, IN, 2};
    brain_t *brain = make_brain();

    CHECK(brain_train(brain, &bad_in, &cfg, NULL) == -1);
    CHECK(brain_train(brain, &bad_out, &cfg, NULL) == -1);
    brain_free(brain);
}

static void test_train_rejects_unopenable_log(void)
{
    brain_train_cfg_t cfg = {.epochs = 1, .log_path = "/nonexistent-dir/x.log"};
    brain_t *brain = make_brain();

    CHECK(brain_train(brain, &DATA, &cfg, NULL) == -1);
    brain_free(brain);
}

int main(void)
{
    fill_dataset();
    tmp_path(log_path, sizeof(log_path), "training.log");
    test_big_net_uses_several_threads();
    test_loss_falls_on_one_thread();
    test_loss_falls_on_four_threads();
    test_one_and_four_threads_agree();
    test_same_threads_same_weights();
    test_uneven_batches_still_learn();
    test_batch_zero_or_too_big_is_full_batch();
    test_max_threads_below_one_runs_on_one_thread();
    test_huge_max_threads_is_bounded();
    test_zero_epochs_leaves_weights_alone();
    test_learns_a_known_line();
    test_log_gets_one_line_per_epoch();
    test_train_rejects_null_and_empty_inputs();
    test_train_rejects_mismatched_dimensions();
    test_train_rejects_unopenable_log();
    return finish("training");
}
