#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>
#include <pthread.h>
#include <string.h>

#define SAMPLES 200
#define THREADS 4
#define IN 6
#define OUT 3

static float inputs[SAMPLES * IN];
static float expected[SAMPLES * OUT];

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {IN, BRAIN_ACT_LINEAR},
        {24, BRAIN_ACT_RELU},
        {OUT, BRAIN_ACT_SOFTMAX},
    };
    brain_t *brain = brain_create(specs, 3);

    if (brain)
        brain_randomize(brain, 11);
    return brain;
}

static void fill_inputs(void)
{
    uint32_t state = 5u;

    for (size_t i = 0; i < SAMPLES * IN; i++) {
        state = state * 1664525u + 1013904223u;
        inputs[i] = (float)(state >> 8) / 8388608.0f - 1.0f;
    }
}

typedef struct {
    const brain_t *brain;
    float *out;
    int ok;
} worker_t;

static void *infer_worker(void *arg)
{
    worker_t *w = arg;
    brain_infer_t *infer = brain_infer_create(w->brain);

    w->ok = infer != NULL;
    for (int round = 0; infer && round < 20; round++)
        for (size_t i = 0; i < SAMPLES; i++)
            brain_infer_predict(
                w->brain, infer, inputs + i * IN, w->out + i * OUT);
    brain_infer_free(infer);
    return NULL;
}

static void test_infer_matches_predict(void)
{
    brain_t *brain = make_brain();
    brain_infer_t *infer = brain_infer_create(brain);
    float a[OUT] = {0};
    float b[OUT] = {0};

    CHECK(infer != NULL);
    for (size_t i = 0; i < SAMPLES; i++) {
        brain_predict(brain, inputs + i * IN, a);
        brain_infer_predict(brain, infer, inputs + i * IN, b);
        CHECK(memcmp(a, b, sizeof a) == 0);
        memcpy(expected + i * OUT, a, sizeof a);
    }
    brain_infer_free(infer);
    brain_free(brain);
}

static void test_infer_is_reentrant_across_threads(void)
{
    brain_t *brain = make_brain();
    worker_t workers[THREADS];
    pthread_t threads[THREADS];
    static float outs[THREADS][SAMPLES * OUT];

    for (int i = 0; i < THREADS; i++) {
        workers[i] = (worker_t){brain, outs[i], 0};
        CHECK(pthread_create(&threads[i], NULL, infer_worker, &workers[i]) == 0);
    }
    for (int i = 0; i < THREADS; i++) {
        pthread_join(threads[i], NULL);
        CHECK(workers[i].ok);
        CHECK(memcmp(outs[i], expected, sizeof expected) == 0);
    }
    brain_free(brain);
}

static void test_predict_batch_matches_predict(void)
{
    brain_t *brain = make_brain();
    static float out[SAMPLES * OUT];
    int thread_counts[] = {1, 2, 4, 0, 300};

    for (size_t t = 0; t < sizeof thread_counts / sizeof thread_counts[0]; t++) {
        memset(out, 0, sizeof out);
        CHECK(brain_predict_batch(
                  brain, inputs, SAMPLES, out, thread_counts[t]) == 0);
        for (size_t i = 0; i < SAMPLES * OUT; i++)
            CHECK(fabsf(out[i] - expected[i]) < 1e-5f);
    }
    brain_free(brain);
}

static void test_predict_batch_edge_cases(void)
{
    brain_t *brain = make_brain();
    float out[OUT];

    CHECK(brain_predict_batch(brain, inputs, 0, out, 1) == 0);
    CHECK(brain_predict_batch(brain, inputs, 1, out, 1) == 0);
    CHECK(fabsf(out[0] - expected[0]) < 1e-5f);
    CHECK(brain_predict_batch(NULL, inputs, 1, out, 1) == -1);
    CHECK(brain_predict_batch(brain, NULL, 1, out, 1) == -1);
    CHECK(brain_predict_batch(brain, inputs, 1, NULL, 1) == -1);
    CHECK(brain_predict_batch(brain, inputs, SIZE_MAX, out, 1) == -1);
    CHECK(strlen(brain_last_error()) > 0);
    brain_free(brain);
}

static void test_infer_rejects_null(void)
{
    brain_t *brain = make_brain();
    brain_infer_t *infer = brain_infer_create(brain);
    float out[OUT] = {-1.0f, -1.0f, -1.0f};

    CHECK(brain_infer_create(NULL) == NULL);
    brain_infer_free(NULL);
    brain_infer_predict(brain, infer, NULL, out);
    CHECK(strcmp(brain_last_error(), "invalid argument") == 0);
    CHECK(out[0] == -1.0f);
    brain_infer_free(infer);
    brain_free(brain);
}

static void test_infer_rejects_other_network(void)
{
    brain_layer_spec_t wide[] = {
        {IN, BRAIN_ACT_LINEAR}, {512, BRAIN_ACT_RELU}, {OUT, BRAIN_ACT_SOFTMAX}};
    brain_layer_spec_t deep[] = {{IN, BRAIN_ACT_LINEAR}, {24, BRAIN_ACT_RELU},
        {24, BRAIN_ACT_RELU}, {OUT, BRAIN_ACT_SOFTMAX}};
    brain_t *small = make_brain();
    brain_t *big = brain_create(wide, 3);
    brain_t *tall = brain_create(deep, 4);
    brain_infer_t *infer = brain_infer_create(small);
    float out[OUT] = {-1.0f, -1.0f, -1.0f};

    brain_infer_predict(big, infer, inputs, out);
    CHECK(out[0] == -1.0f);
    CHECK(strcmp(brain_last_error(), "infer was created for a different network") == 0);
    brain_infer_predict(tall, infer, inputs, out);
    CHECK(out[0] == -1.0f);
    brain_infer_predict(small, infer, inputs, out);
    CHECK(out[0] >= 0.0f);
    brain_infer_free(infer);
    brain_free(small);
    brain_free(big);
    brain_free(tall);
}

int main(void)
{
    fill_inputs();
    test_infer_matches_predict();
    test_infer_is_reentrant_across_threads();
    test_predict_batch_matches_predict();
    test_predict_batch_edge_cases();
    test_infer_rejects_null();
    test_infer_rejects_other_network();
    return finish("infer");
}
