#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SAMPLES 512
#define IN 64
#define OUT 10
#define EPOCHS 50
#define PREDICTS 20000

static float inputs[SAMPLES * IN];
static float targets[SAMPLES * OUT];

static double now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static float unit(void)
{
    return (float)rand() / (float)RAND_MAX;
}

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {IN, BRAIN_ACT_LINEAR},
        {128, BRAIN_ACT_SIGMOID},
        {128, BRAIN_ACT_SIGMOID},
        {OUT, BRAIN_ACT_SIGMOID},
    };
    brain_t *brain = brain_create(specs, 4);

    brain_randomize(brain, 1);
    return brain;
}

static void bench_train(size_t batch, int threads)
{
    brain_dataset_t data = {inputs, targets, SAMPLES, IN, OUT};
    brain_train_cfg_t cfg = {
        .epochs = EPOCHS,
        .batch_size = batch,
        .learning_rate = 0.1f,
        .max_threads = threads,
    };
    brain_t *brain = make_brain();
    double start = now();
    double secs;

    brain_train(brain, &data, &cfg, NULL);
    secs = now() - start;
    printf("train  batch %-3zu threads %d  %7.3f s  %9.0f samples/s\n", batch,
        threads, secs, (double)(SAMPLES * EPOCHS) / secs);
    brain_free(brain);
}

static void bench_predict(void)
{
    brain_t *brain = make_brain();
    float out[OUT];
    double start = now();
    double secs;

    for (size_t i = 0; i < PREDICTS; i++)
        brain_predict(brain, inputs + (i % SAMPLES) * IN, out);
    secs = now() - start;
    printf("predict                          %7.3f s  %9.0f calls/s\n", secs,
        (double)PREDICTS / secs);
    brain_free(brain);
}

int main(void)
{
    srand(1);
    for (size_t i = 0; i < SAMPLES * IN; i++)
        inputs[i] = unit();
    for (size_t i = 0; i < SAMPLES * OUT; i++)
        targets[i] = unit();
    printf("network 64-128-128-10 (sigmoid), %d samples, %d epochs\n", SAMPLES,
        EPOCHS);
    bench_train(1, 1);
    bench_train(32, 1);
    bench_train(32, 4);
    bench_train(128, 4);
    bench_predict();
    return 0;
}
