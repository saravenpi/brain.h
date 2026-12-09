/*
 * Made by saravenpi 2024
 * project: brain.h
 * file: brain.h
 *
 * Single-header feedforward neural network library.
 *
 * In exactly one .c file, define BRAIN_IMPLEMENTATION before including:
 *
 *     #define BRAIN_IMPLEMENTATION
 *     #include "brain.h"
 *
 * Everywhere else, include it plainly. Needs a C11 compiler with POSIX
 * threads; link with -lm -pthread. Build with -O3 (add -march=native on
 * the machine that runs it) for the fastest loops.
 */

#ifndef BRAIN_H
#define BRAIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct brain brain_t;

/*
 * BRAIN_ACT_SOFTMAX normalises a layer so its outputs are positive and sum to
 * 1. It is valid only on the last layer (brain_create rejects it elsewhere).
 * Use it with BRAIN_LOSS_CROSS_ENTROPY for classification.
 */
typedef enum {
    BRAIN_ACT_LINEAR = 0,
    BRAIN_ACT_SIGMOID,
    BRAIN_ACT_RELU,
    BRAIN_ACT_LEAKY_RELU,
    BRAIN_ACT_TANH,
    BRAIN_ACT_SOFTMAX,
} brain_activation_t;

typedef enum {
    BRAIN_LOSS_MSE = 0,
    BRAIN_LOSS_CROSS_ENTROPY,
} brain_loss_t;

typedef enum {
    BRAIN_OPT_SGD = 0,
    BRAIN_OPT_MOMENTUM,
    BRAIN_OPT_ADAM,
} brain_optimizer_t;

typedef enum {
    BRAIN_PREC_F32 = 0,
    BRAIN_PREC_F16,
    BRAIN_PREC_I8,
} brain_precision_t;

typedef struct {
    size_t size;
    brain_activation_t activation;
} brain_layer_spec_t;

typedef struct {
    const float *inputs;
    const float *targets;
    size_t nb_samples;
    size_t input_dim;
    size_t output_dim;
} brain_dataset_t;

/*
 * Passed to the epoch callback after every finished epoch. epoch counts from
 * 1. train_loss is the mean loss over the training samples while the epoch
 * ran. val_loss is the mean loss over the held-out samples after it; it is 0
 * and has_validation is 0 when validation_split is 0.
 */
typedef struct {
    size_t epoch;
    float learning_rate;
    float train_loss;
    float val_loss;
    int has_validation;
} brain_epoch_info_t;

/*
 * Called on the thread that runs brain_train. user is the cfg->user pointer.
 * Return 0 to go on, anything else to stop training after this epoch.
 */
typedef int (*brain_epoch_fn)(const brain_epoch_info_t *info, void *user);

typedef struct {
    size_t epochs;
    size_t batch_size;
    float learning_rate;
    int max_threads;
    const char *log_path;
    uint32_t seed;
    brain_loss_t loss;
    brain_optimizer_t optimizer;
    float momentum;
    float beta1;
    float beta2;
    float epsilon;
    float weight_decay;
    float lr_decay;
    float clip_norm;
    float validation_split;
    size_t patience;
    brain_epoch_fn on_epoch;
    void *user;
} brain_train_cfg_t;

typedef struct brain_infer brain_infer_t;

/*
 * Builds a network from nb_specs layer specs: specs[0] is the input layer
 * (its activation is ignored), the last one is the output layer. Weights are
 * randomized (Xavier, or He for ReLU layers) from a time-based seed.
 * Returns NULL on invalid specs (fewer than 2 layers, a size of 0, an unknown
 * activation, a size above 65536, more than 1024 layers) or on allocation
 * failure.
 */
brain_t *brain_create(const brain_layer_spec_t *specs, size_t nb_specs);

void brain_free(brain_t *brain);

/* Re-draws every weight from the given seed and zeroes the biases. */
void brain_randomize(brain_t *brain, uint32_t seed);

size_t brain_input_dim(const brain_t *brain);
size_t brain_output_dim(const brain_t *brain);

/*
 * Forward pass. input holds input_dim floats, output receives output_dim
 * floats. Not reentrant: do not call it concurrently on the same brain.
 */
void brain_predict(brain_t *brain, const float *input, float *output);

/*
 * Mini-batch training. Samples are reshuffled every epoch. The loss is
 * 0.5 * sum((output - target)^2) per sample for BRAIN_LOSS_MSE. For
 * BRAIN_LOSS_CROSS_ENTROPY it is categorical cross-entropy on a softmax output
 * and binary cross-entropy on a sigmoid output; any other output activation is
 * rejected. The gradient is averaged over each batch, then the optimizer
 * takes a step with it:
 *   BRAIN_OPT_SGD       w -= lr * g
 *   BRAIN_OPT_MOMENTUM  v = momentum * v + g, w -= lr * v
 *                       (momentum 0 means 0.9)
 *   BRAIN_OPT_ADAM      bias-corrected moments (beta1 0 means 0.9, beta2 0
 *                       means 0.999, epsilon 0 means 1e-8)
 * The step count for Adam runs over all batches of all epochs.
 * learning_rate is the rate of epoch 1. lr_decay in [0, 1] multiplies it once
 * per epoch, so epoch e uses learning_rate * lr_decay^(e-1); 0 or 1 keeps it
 * constant. weight_decay >= 0 is decoupled: every weight (biases excluded)
 * shrinks by lr * weight_decay on each batch. clip_norm >= 0 rescales the
 * averaged gradient so its global L2 norm is at most clip_norm; 0 turns
 * clipping off. momentum, beta1 and beta2 lie in [0, 1); epsilon, weight_decay
 * and clip_norm must be finite and not negative.
 * Each batch is split across up to max_threads (capped at 256) persistent
 * worker threads, each with its own workspace; batches too small to pay for
 * the hand-off run on fewer threads, down to one.
 * seed drives the per-epoch shuffle (0 picks a fixed default), so the same
 * seed gives the same sample order on every run. validation_split in [0, 1)
 * holds out that fraction of the samples, rounded down and chosen by one
 * shuffle with seed: they are never trained on, and their mean loss is
 * measured after every epoch. With a validation set the weights of the epoch
 * with the lowest validation loss are restored when training ends, and
 * patience > 0 stops training once that many epochs in a row fail to beat it
 * (patience 0 never stops early). on_epoch, when set, runs after every epoch
 * (see brain_epoch_fn) and may stop training. final_loss is the training loss
 * of the last epoch that ran.
 * batch_size 0 (or above the number of training samples) means full batch;
 * max_threads below 1 means 1. When log_path is set, "epoch train_loss" lines
 * (plus " val_loss" with a validation set) are appended to it.
 * final_loss may be NULL. Returns 0 on success, -1 on invalid arguments, a
 * dimension mismatch, an allocation failure, a log file that cannot be
 * opened or a diverged run. A batch or epoch loss that is NaN or Inf stops
 * training at once with brain_last_error set to "loss diverged (NaN or Inf)".
 * The weights keep the last update applied before that point, so reload or
 * re-randomize them before reuse.
 */
int brain_train(brain_t *brain, const brain_dataset_t *dataset,
    const brain_train_cfg_t *cfg, float *final_loss);

/*
 * Message describing the last failure of a brain_* call on this thread, or
 * an empty string when none has failed yet. Successful calls leave it as it
 * was. The pointer stays valid for the life of the thread; the text changes at
 * the next failure on the same thread.
 */
const char *brain_last_error(void);

/*
 * Reentrant inference. A brain_infer_t owns the scratch buffers of one
 * forward pass. Any number of threads may predict on the same const brain at
 * once as long as each thread uses its own brain_infer_t. Returns NULL on
 * allocation failure. brain_infer_predict leaves output untouched and sets
 * brain_last_error when an argument is NULL or when infer was created for a
 * network with a different shape.
 */
brain_infer_t *brain_infer_create(const brain_t *brain);
void brain_infer_free(brain_infer_t *infer);
void brain_infer_predict(const brain_t *brain, brain_infer_t *infer,
    const float *input, float *output);

/*
 * Forward pass over n samples (inputs: n * input_dim floats, outputs:
 * n * output_dim floats), split across up to max_threads threads (below 1
 * means 1; small inputs run on fewer threads). Returns 0 on success, -1 on
 * invalid arguments or allocation failure.
 */
int brain_predict_batch(const brain_t *brain, const float *inputs, size_t n,
    float *outputs, int max_threads);

/*
 * Writes the network as float32 (lossless) in format version 2: little-endian
 * header, layer specs, weights and biases, then a CRC-32 trailer. The file is
 * written to "<path>.tmp" and renamed over path, so a failed save leaves any
 * existing file at path untouched. Do not save to the same path from two
 * threads at once. Returns 0 on success, -1 on error. docs/FORMAT.md has the
 * byte layout.
 */
int brain_save(const brain_t *brain, const char *path);

/*
 * Same as brain_save with a chosen weight precision. BRAIN_PREC_F32 is
 * lossless. BRAIN_PREC_F16 stores IEEE binary16 values, rounded to nearest
 * even: a relative error of at most 2^-11 for normal values, an absolute error
 * of at most 2^-25 below 2^-14, and magnitudes from 65520 up become infinity.
 * BRAIN_PREC_I8 stores int8 values with a float32 scale per layer for the
 * weights and one for the biases, scale = max|x| / 127: each value is off by
 * at most max|x| / 254 of its layer. Non-finite weights cannot be saved as
 * BRAIN_PREC_I8. Returns -1 on an unknown precision or on error. brain_load
 * reads every precision and returns a float32 network.
 */
int brain_save_as(const brain_t *brain, const char *path,
    brain_precision_t precision);

/*
 * Returns NULL when the file is missing, truncated or malformed, when its
 * CRC-32 does not match (version 2), or when its size is not exactly the size
 * its header describes (trailing bytes count as malformed). Reads version 1
 * and version 2 files at every precision. The size is checked before the
 * network is allocated.
 */
brain_t *brain_load(const char *path);

#ifdef __cplusplus
}
#endif

#endif

#ifdef BRAIN_IMPLEMENTATION
#ifndef BRAIN_IMPLEMENTED
#define BRAIN_IMPLEMENTED

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "brain.h stores floats as they sit in memory and needs a little-endian host"
#endif

#define BRAIN_ALIGN 64
#define BRAIN_MAX_LAYERS 1024
#define BRAIN_MAX_SIZE 65536
#define BRAIN_PAR_GRAIN 8192
#define BRAIN_CHUNK 32
#define BRAIN_KC 128
#define BRAIN_MAX_THREADS 256
#define BRAIN_FILE_VERSION 2u
#define BRAIN_FILE_VERSION_1 1u

typedef struct {
    size_t in_dim;
    size_t out_dim;
    brain_activation_t activation;
    float *w;
    float *b;
} brain_layer_t;

typedef struct {
    float *z;
    float *a;
    float *delta;
    float *dw;
    float *db;
} brain_buffers_t;

typedef struct {
    brain_buffers_t *layers;
    float *arena;
    float *input;
    double loss;
    brain_loss_t loss_kind;
} brain_workspace_t;

struct brain {
    size_t input_dim;
    size_t output_dim;
    size_t nb_layers;
    size_t nb_weights;
    brain_layer_t *layers;
    float *arena;
    brain_workspace_t *infer;
};

static size_t brain_mul(size_t a, size_t b)
{
    return a && b > SIZE_MAX / a ? SIZE_MAX : a * b;
}

static size_t brain_add(size_t a, size_t b)
{
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

static size_t brain_pad(size_t floats)
{
    return floats > SIZE_MAX - 15 ? SIZE_MAX : (floats + 15) & ~(size_t)15;
}

static _Thread_local char brain_error_buf[160];

static void brain_set_error(const char *msg)
{
    snprintf(brain_error_buf, sizeof(brain_error_buf), "%s", msg);
}

const char *brain_last_error(void)
{
    return brain_error_buf;
}

static float *brain_arena_alloc(size_t floats)
{
    size_t padded = brain_pad(floats);
    size_t bytes;
    float *arena;

    if (padded > SIZE_MAX / sizeof(float))
        return NULL;
    bytes = padded * sizeof(float);
    arena = aligned_alloc(BRAIN_ALIGN, bytes);
    if (arena)
        memset(arena, 0, bytes);
    return arena;
}

static uint32_t brain_rand_next(uint32_t *state)
{
    uint32_t x = *state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

#if defined(__GNUC__) || defined(__clang__)
typedef float brain_v4 __attribute__((vector_size(16)));

static inline float brain_dot(
    const float *restrict a, const float *restrict b, size_t n)
{
    brain_v4 acc0 = {0}, acc1 = {0}, acc2 = {0}, acc3 = {0};
    brain_v4 va, vb;
    float sum;
    size_t j = 0;

    for (; j + 16 <= n; j += 16) {
        memcpy(&va, a + j, sizeof va);
        memcpy(&vb, b + j, sizeof vb);
        acc0 += va * vb;
        memcpy(&va, a + j + 4, sizeof va);
        memcpy(&vb, b + j + 4, sizeof vb);
        acc1 += va * vb;
        memcpy(&va, a + j + 8, sizeof va);
        memcpy(&vb, b + j + 8, sizeof vb);
        acc2 += va * vb;
        memcpy(&va, a + j + 12, sizeof va);
        memcpy(&vb, b + j + 12, sizeof vb);
        acc3 += va * vb;
    }
    acc0 = (acc0 + acc2) + (acc1 + acc3);
    sum = (acc0[0] + acc0[2]) + (acc0[1] + acc0[3]);
    for (; j < n; j++)
        sum += a[j] * b[j];
    return sum;
}

static void brain_tile_nt(const float *a, const float *w, size_t k,
    const float *bias, float *c, size_t ldc)
{
    brain_v4 acc[4][4];
    brain_v4 va[4], vw[4];
    size_t q = 0;

    memset(acc, 0, sizeof acc);
    for (; q + 4 <= k; q += 4) {
        for (size_t i = 0; i < 4; i++) {
            memcpy(&va[i], a + i * k + q, sizeof va[i]);
            memcpy(&vw[i], w + i * k + q, sizeof vw[i]);
        }
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 4; j++)
                acc[i][j] += va[i] * vw[j];
    }
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 4; j++) {
            float sum = (acc[i][j][0] + acc[i][j][2]) +
                (acc[i][j][1] + acc[i][j][3]);

            for (size_t t = q; t < k; t++)
                sum += a[i * k + t] * w[j * k + t];
            c[i * ldc + j] = bias[j] + sum;
        }
}

static void brain_tile_acc(const float *a, size_t sai, size_t sap,
    const float *b, size_t ldb, float *c, size_t ldc, size_t len)
{
    brain_v4 lo[4], hi[4], b0, b1;
    float av;

    for (size_t i = 0; i < 4; i++) {
        memcpy(&lo[i], c + i * ldc, sizeof lo[i]);
        memcpy(&hi[i], c + i * ldc + 4, sizeof hi[i]);
    }
    for (size_t q = 0; q < len; q++) {
        memcpy(&b0, b + q * ldb, sizeof b0);
        memcpy(&b1, b + q * ldb + 4, sizeof b1);
        for (size_t i = 0; i < 4; i++) {
            av = a[i * sai + q * sap];
            lo[i] += av * b0;
            hi[i] += av * b1;
        }
    }
    for (size_t i = 0; i < 4; i++) {
        memcpy(c + i * ldc, &lo[i], sizeof lo[i]);
        memcpy(c + i * ldc + 4, &hi[i], sizeof hi[i]);
    }
}
#else
static inline float brain_dot(
    const float *restrict a, const float *restrict b, size_t n)
{
    float acc[16] = {0};
    float sum = 0.0f;
    size_t j = 0;

    for (; j + 16 <= n; j += 16)
        for (size_t k = 0; k < 16; k++)
            acc[k] += a[j + k] * b[j + k];
    for (size_t k = 0; k < 8; k++)
        acc[k] += acc[k + 8];
    for (size_t k = 0; k < 4; k++)
        acc[k] += acc[k + 4];
    sum = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    for (; j < n; j++)
        sum += a[j] * b[j];
    return sum;
}

static void brain_tile_nt(const float *a, const float *w, size_t k,
    const float *bias, float *c, size_t ldc)
{
    float acc[4][4] = {{0}};

    for (size_t t = 0; t < k; t++)
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 4; j++)
                acc[i][j] += a[i * k + t] * w[j * k + t];
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 4; j++)
            c[i * ldc + j] = bias[j] + acc[i][j];
}

static void brain_tile_acc(const float *a, size_t sai, size_t sap,
    const float *b, size_t ldb, float *c, size_t ldc, size_t len)
{
    float acc[4][8];

    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 8; j++)
            acc[i][j] = c[i * ldc + j];
    for (size_t q = 0; q < len; q++)
        for (size_t i = 0; i < 4; i++)
            for (size_t j = 0; j < 8; j++)
                acc[i][j] += a[i * sai + q * sap] * b[q * ldb + j];
    for (size_t i = 0; i < 4; i++)
        for (size_t j = 0; j < 8; j++)
            c[i * ldc + j] = acc[i][j];
}
#endif

static inline void brain_axpy(
    float *restrict y, const float *restrict x, float a, size_t n)
{
    for (size_t j = 0; j < n; j++)
        y[j] += a * x[j];
}

static void brain_softmax(const float *z, float *a, size_t n)
{
    float max = z[0];
    float sum = 0.0f;

    for (size_t i = 1; i < n; i++)
        if (z[i] > max)
            max = z[i];
    for (size_t i = 0; i < n; i++) {
        a[i] = expf(z[i] - max);
        sum += a[i];
    }
    for (size_t i = 0; i < n; i++)
        a[i] /= sum;
}

static void brain_softmax_grad(const float *a, float *delta, size_t n)
{
    float dot = 0.0f;

    for (size_t i = 0; i < n; i++)
        dot += delta[i] * a[i];
    for (size_t i = 0; i < n; i++)
        delta[i] = a[i] * (delta[i] - dot);
}

static void brain_gemm_nt(size_t m, size_t n, size_t k,
    const float *a, const float *w, const float *bias, float *c)
{
    size_t m4 = m - m % 4;
    size_t n4 = n - n % 4;

    for (size_t j = 0; j < n4; j += 4)
        for (size_t i = 0; i < m4; i += 4)
            brain_tile_nt(a + i * k, w + j * k, k, bias + j, c + i * n + j, n);
    for (size_t i = 0; i < m; i++)
        for (size_t j = i < m4 ? n4 : 0; j < n; j++)
            c[i * n + j] = bias[j] + brain_dot(a + i * k, w + j * k, k);
}

static void brain_gemm_acc(size_t m, size_t n, size_t p,
    const float *a, size_t sai, size_t sap,
    const float *b, size_t ldb, float *c, size_t ldc)
{
    size_t m4 = m - m % 4;
    size_t n8 = n - n % 8;

    for (size_t q0 = 0; q0 < p; q0 += BRAIN_KC) {
        size_t len = p - q0 < BRAIN_KC ? p - q0 : BRAIN_KC;

        for (size_t j = 0; j < n8; j += 8)
            for (size_t i = 0; i < m4; i += 4)
                brain_tile_acc(a + i * sai + q0 * sap, sai, sap,
                    b + q0 * ldb + j, ldb, c + i * ldc + j, ldc, len);
    }
    for (size_t i = 0; i < m4; i++)
        for (size_t q = 0; q < p; q++)
            brain_axpy(c + i * ldc + n8, b + q * ldb + n8,
                a[i * sai + q * sap], n - n8);
    for (size_t i = m4; i < m; i++)
        for (size_t q = 0; q < p; q++)
            brain_axpy(c + i * ldc, b + q * ldb, a[i * sai + q * sap], n);
}

static void brain_act_apply(
    brain_activation_t act, const float *z, float *a, size_t n)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        for (size_t i = 0; i < n; i++)
            a[i] = 1.0f / (1.0f + expf(-z[i]));
        break;
    case BRAIN_ACT_RELU:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i] > 0.0f ? z[i] : 0.0f;
        break;
    case BRAIN_ACT_LEAKY_RELU:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i] > 0.0f ? z[i] : 0.01f * z[i];
        break;
    case BRAIN_ACT_TANH:
        for (size_t i = 0; i < n; i++)
            a[i] = tanhf(z[i]);
        break;
    case BRAIN_ACT_SOFTMAX:
        brain_softmax(z, a, n);
        break;
    case BRAIN_ACT_LINEAR:
    default:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i];
        break;
    }
}

static void brain_act_grad(brain_activation_t act, const float *z,
    const float *a, float *delta, size_t n)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        for (size_t i = 0; i < n; i++)
            delta[i] *= a[i] * (1.0f - a[i]);
        break;
    case BRAIN_ACT_RELU:
        for (size_t i = 0; i < n; i++)
            delta[i] *= z[i] > 0.0f ? 1.0f : 0.0f;
        break;
    case BRAIN_ACT_LEAKY_RELU:
        for (size_t i = 0; i < n; i++)
            delta[i] *= z[i] > 0.0f ? 1.0f : 0.01f;
        break;
    case BRAIN_ACT_TANH:
        for (size_t i = 0; i < n; i++)
            delta[i] *= 1.0f - a[i] * a[i];
        break;
    case BRAIN_ACT_SOFTMAX:
        brain_softmax_grad(a, delta, n);
        break;
    case BRAIN_ACT_LINEAR:
    default:
        break;
    }
}

static size_t brain_workspace_layer_floats(
    const brain_layer_t *layer, size_t rows, int training)
{
    size_t n = brain_pad(brain_mul(rows, layer->out_dim));

    if (!training)
        return brain_mul(2, n);
    return brain_add(brain_add(brain_mul(3, n), brain_pad(layer->out_dim)),
        brain_pad(brain_mul(layer->in_dim, layer->out_dim)));
}

static void brain_workspace_layout(brain_workspace_t *ws,
    const brain_t *brain, size_t rows, int training)
{
    brain_buffers_t *buf;
    size_t n;
    float *cursor = ws->arena + brain_pad(brain_mul(rows, brain->input_dim));

    ws->input = ws->arena;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        buf = &ws->layers[i];
        n = brain_pad(brain_mul(rows, brain->layers[i].out_dim));
        buf->z = cursor;
        buf->a = cursor + n;
        cursor += 2 * n;
        if (!training)
            continue;
        buf->delta = cursor;
        buf->db = cursor + n;
        buf->dw = buf->db + brain_pad(brain->layers[i].out_dim);
        cursor = buf->dw +
            brain_pad(brain->layers[i].in_dim * brain->layers[i].out_dim);
    }
}

static brain_workspace_t *brain_workspace_build(
    const brain_t *brain, size_t rows, int training)
{
    brain_workspace_t *ws = calloc(1, sizeof(*ws));
    size_t total = brain_pad(brain_mul(rows, brain->input_dim));

    if (!ws)
        return NULL;
    ws->layers = calloc(brain->nb_layers, sizeof(brain_buffers_t));
    for (size_t i = 0; ws->layers && i < brain->nb_layers; i++)
        total = brain_add(total,
            brain_workspace_layer_floats(&brain->layers[i], rows, training));
    ws->arena = ws->layers ? brain_arena_alloc(total) : NULL;
    if (!ws->arena) {
        free(ws->layers);
        free(ws);
        return NULL;
    }
    brain_workspace_layout(ws, brain, rows, training);
    return ws;
}

static brain_workspace_t *brain_workspace_create_rows(
    const brain_t *brain, size_t rows)
{
    return brain_workspace_build(brain, rows, 1);
}

static brain_workspace_t *brain_workspace_create_infer(
    const brain_t *brain, size_t rows)
{
    return brain_workspace_build(brain, rows, 0);
}

static void brain_workspace_free(brain_workspace_t *ws)
{
    if (!ws)
        return;
    free(ws->arena);
    free(ws->layers);
    free(ws);
}

static int brain_specs_valid(const brain_layer_spec_t *specs, size_t nb_specs)
{
    if (!specs || nb_specs < 2 || nb_specs > BRAIN_MAX_LAYERS + 1)
        return 0;
    for (size_t i = 0; i < nb_specs; i++) {
        if (specs[i].size == 0 || specs[i].size > BRAIN_MAX_SIZE)
            return 0;
        if (i > 0 && (unsigned)specs[i].activation > BRAIN_ACT_SOFTMAX)
            return 0;
        if (i > 0 && i + 1 < nb_specs &&
            specs[i].activation == BRAIN_ACT_SOFTMAX)
            return 0;
    }
    return 1;
}

static int brain_alloc(brain_t *brain, const brain_layer_spec_t *specs)
{
    size_t total = 0;
    size_t weights;
    float *cursor;

    brain->layers = calloc(brain->nb_layers, sizeof(brain_layer_t));
    if (!brain->layers)
        return -1;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        brain->layers[i].in_dim = specs[i].size;
        brain->layers[i].out_dim = specs[i + 1].size;
        brain->layers[i].activation = specs[i + 1].activation;
        weights = brain_mul(specs[i].size, specs[i + 1].size);
        brain->nb_weights = brain_add(brain->nb_weights, weights);
        total = brain_add(total, brain_pad(weights));
        total = brain_add(total, brain_pad(specs[i + 1].size));
    }
    brain->arena = brain_arena_alloc(total);
    if (!brain->arena)
        return -1;
    cursor = brain->arena;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        brain->layers[i].w = cursor;
        cursor += brain_pad(brain->layers[i].in_dim * brain->layers[i].out_dim);
        brain->layers[i].b = cursor;
        cursor += brain_pad(brain->layers[i].out_dim);
    }
    brain->infer = brain_workspace_create_infer(brain, 1);
    return brain->infer ? 0 : -1;
}

static brain_t *brain_new(const brain_layer_spec_t *specs, size_t nb_specs)
{
    brain_t *brain;

    if (!brain_specs_valid(specs, nb_specs)) {
        brain_set_error("invalid layer specs");
        return NULL;
    }
    brain = calloc(1, sizeof(*brain));
    if (!brain) {
        brain_set_error("out of memory");
        return NULL;
    }
    brain->input_dim = specs[0].size;
    brain->output_dim = specs[nb_specs - 1].size;
    brain->nb_layers = nb_specs - 1;
    if (brain_alloc(brain, specs) != 0) {
        brain_set_error("out of memory");
        brain_free(brain);
        return NULL;
    }
    return brain;
}

brain_t *brain_create(const brain_layer_spec_t *specs, size_t nb_specs)
{
    brain_t *brain = brain_new(specs, nb_specs);

    if (brain)
        brain_randomize(
            brain, (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)brain);
    return brain;
}

void brain_free(brain_t *brain)
{
    if (!brain)
        return;
    brain_workspace_free(brain->infer);
    free(brain->arena);
    free(brain->layers);
    free(brain);
}

static float brain_weight_limit(const brain_layer_t *layer)
{
    if (layer->activation == BRAIN_ACT_RELU ||
        layer->activation == BRAIN_ACT_LEAKY_RELU)
        return sqrtf(6.0f / (float)layer->in_dim);
    return sqrtf(6.0f / (float)(layer->in_dim + layer->out_dim));
}

void brain_randomize(brain_t *brain, uint32_t seed)
{
    uint32_t state = seed ? seed : 0x9E3779B9u;
    float limit;
    size_t count;

    if (!brain)
        return;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        limit = brain_weight_limit(&brain->layers[i]);
        count = brain->layers[i].in_dim * brain->layers[i].out_dim;
        for (size_t k = 0; k < count; k++)
            brain->layers[i].w[k] = limit *
                ((float)(brain_rand_next(&state) >> 8) / 8388608.0f - 1.0f);
        memset(brain->layers[i].b, 0, brain->layers[i].out_dim * sizeof(float));
    }
}

size_t brain_input_dim(const brain_t *brain)
{
    return brain ? brain->input_dim : 0;
}

size_t brain_output_dim(const brain_t *brain)
{
    return brain ? brain->output_dim : 0;
}

static void brain_layer_forward(
    const brain_layer_t *layer, const float *x, brain_buffers_t *buf)
{
    for (size_t i = 0; i < layer->out_dim; i++)
        buf->z[i] = layer->b[i] +
            brain_dot(layer->w + i * layer->in_dim, x, layer->in_dim);
    brain_act_apply(layer->activation, buf->z, buf->a, layer->out_dim);
}

static void brain_forward(
    const brain_t *brain, brain_workspace_t *ws, const float *input)
{
    const float *x = input;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        brain_layer_forward(&brain->layers[l], x, &ws->layers[l]);
        x = ws->layers[l].a;
    }
}

void brain_predict(brain_t *brain, const float *input, float *output)
{
    const brain_buffers_t *last;

    if (!brain || !input || !output)
        return;
    last = &brain->infer->layers[brain->nb_layers - 1];
    brain_forward(brain, brain->infer, input);
    memcpy(output, last->a, brain->output_dim * sizeof(float));
}

struct brain_infer {
    brain_workspace_t *ws;
    size_t nb_layers;
    size_t *dims;
};

static int brain_infer_fits(const brain_t *brain, const brain_infer_t *infer)
{
    if (infer->nb_layers != brain->nb_layers ||
        infer->dims[0] != brain->input_dim)
        return 0;
    for (size_t l = 0; l < brain->nb_layers; l++)
        if (infer->dims[l + 1] != brain->layers[l].out_dim)
            return 0;
    return 1;
}

brain_infer_t *brain_infer_create(const brain_t *brain)
{
    brain_infer_t *infer;

    if (!brain) {
        brain_set_error("invalid argument");
        return NULL;
    }
    infer = calloc(1, sizeof(*infer));
    if (infer) {
        infer->nb_layers = brain->nb_layers;
        infer->dims = calloc(brain->nb_layers + 1, sizeof(*infer->dims));
        infer->ws = brain_workspace_create_infer(brain, 1);
    }
    if (!infer || !infer->dims || !infer->ws) {
        if (infer) {
            free(infer->dims);
            brain_workspace_free(infer->ws);
        }
        free(infer);
        brain_set_error("out of memory");
        return NULL;
    }
    infer->dims[0] = brain->input_dim;
    for (size_t l = 0; l < brain->nb_layers; l++)
        infer->dims[l + 1] = brain->layers[l].out_dim;
    return infer;
}

void brain_infer_free(brain_infer_t *infer)
{
    if (!infer)
        return;
    brain_workspace_free(infer->ws);
    free(infer->dims);
    free(infer);
}

void brain_infer_predict(const brain_t *brain, brain_infer_t *infer,
    const float *input, float *output)
{
    const brain_buffers_t *last;

    if (!brain || !infer || !input || !output) {
        brain_set_error("invalid argument");
        return;
    }
    if (!brain_infer_fits(brain, infer)) {
        brain_set_error("infer was created for a different network");
        return;
    }
    last = &infer->ws->layers[brain->nb_layers - 1];
    brain_forward(brain, infer->ws, input);
    memcpy(output, last->a, brain->output_dim * sizeof(float));
}

static float brain_lr_at(const brain_train_cfg_t *cfg, size_t epoch)
{
    if (cfg->lr_decay > 0.0f && cfg->lr_decay < 1.0f)
        return (float)((double)cfg->learning_rate *
            pow((double)cfg->lr_decay, (double)(epoch - 1)));
    return cfg->learning_rate;
}

static double brain_sample_loss(brain_loss_t loss, brain_activation_t out_act,
    const float *out, const float *target, size_t n)
{
    double sum = 0.0;
    double o;
    double t;
    float err;

    for (size_t i = 0; i < n; i++) {
        o = out[i];
        t = target[i];
        if (loss != BRAIN_LOSS_CROSS_ENTROPY) {
            err = out[i] - target[i];
            sum += 0.5 * (double)err * (double)err;
        } else if (out_act == BRAIN_ACT_SOFTMAX) {
            sum -= t * log(fmax(o, 1e-7));
        } else {
            sum -= t * log(fmax(o, 1e-7)) +
                (1.0 - t) * log(fmax(1.0 - o, 1e-7));
        }
    }
    return sum;
}

static void brain_batch_forward(
    const brain_t *brain, brain_workspace_t *ws, size_t rows)
{
    const brain_layer_t *layer;
    brain_buffers_t *buf;
    const float *x = ws->input;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer = &brain->layers[l];
        buf = &ws->layers[l];
        brain_gemm_nt(rows, layer->out_dim, layer->in_dim, x, layer->w,
            layer->b, buf->z);
        if (layer->activation == BRAIN_ACT_SOFTMAX)
            for (size_t r = 0; r < rows; r++)
                brain_softmax(buf->z + r * layer->out_dim,
                    buf->a + r * layer->out_dim, layer->out_dim);
        else
            brain_act_apply(
                layer->activation, buf->z, buf->a, rows * layer->out_dim);
        x = buf->a;
    }
}

static void brain_output_delta(const brain_t *brain, brain_buffers_t *buf,
    const float *target, double *loss, brain_loss_t kind)
{
    const brain_layer_t *layer = &brain->layers[brain->nb_layers - 1];

    for (size_t i = 0; i < layer->out_dim; i++)
        buf->delta[i] = buf->a[i] - target[i];
    *loss += brain_sample_loss(
        kind, layer->activation, buf->a, target, layer->out_dim);
    if (kind == BRAIN_LOSS_CROSS_ENTROPY)
        return;
    brain_act_grad(
        layer->activation, buf->z, buf->a, buf->delta, layer->out_dim);
}

static void brain_batch_output_delta(const brain_t *brain,
    brain_workspace_t *ws, const brain_dataset_t *data, const size_t *order,
    size_t rows)
{
    brain_buffers_t *last = &ws->layers[brain->nb_layers - 1];
    size_t out = brain->output_dim;
    brain_buffers_t row;

    for (size_t r = 0; r < rows; r++) {
        row.z = last->z + r * out;
        row.a = last->a + r * out;
        row.delta = last->delta + r * out;
        brain_output_delta(brain, &row, data->targets + order[r] * out,
            &ws->loss, ws->loss_kind);
    }
}

static void brain_accumulate(const brain_layer_t *layer, brain_buffers_t *buf,
    const float *prev_a, size_t rows)
{
    brain_gemm_acc(layer->out_dim, layer->in_dim, rows, buf->delta, 1,
        layer->out_dim, prev_a, layer->in_dim, buf->dw, layer->in_dim);
    for (size_t r = 0; r < rows; r++)
        brain_axpy(buf->db, buf->delta + r * layer->out_dim, 1.0f,
            layer->out_dim);
}

static void brain_propagate(const brain_layer_t *layer,
    const brain_buffers_t *buf, const brain_layer_t *prev_layer,
    brain_buffers_t *prev, size_t rows)
{
    memset(prev->delta, 0, rows * layer->in_dim * sizeof(float));
    brain_gemm_acc(rows, layer->in_dim, layer->out_dim, buf->delta,
        layer->out_dim, 1, layer->w, layer->in_dim, prev->delta,
        layer->in_dim);
    brain_act_grad(prev_layer->activation, prev->z, prev->a, prev->delta,
        rows * layer->in_dim);
}

static void brain_backprop(const brain_t *brain, brain_workspace_t *ws,
    const float *input, size_t rows)
{
    const float *prev_a;

    for (size_t l = brain->nb_layers; l-- > 0;) {
        prev_a = l == 0 ? input : ws->layers[l - 1].a;
        brain_accumulate(&brain->layers[l], &ws->layers[l], prev_a, rows);
        if (l > 0)
            brain_propagate(&brain->layers[l], &ws->layers[l],
                &brain->layers[l - 1], &ws->layers[l - 1], rows);
    }
}

static void brain_backward(const brain_t *brain, brain_workspace_t *ws,
    const float *input, const float *target)
{
    brain_output_delta(brain, &ws->layers[brain->nb_layers - 1], target,
        &ws->loss, ws->loss_kind);
    brain_backprop(brain, ws, input, 1);
}

typedef struct {
    const brain_t *brain;
    const float *inputs;
    float *outputs;
    size_t count;
    int failed;
} brain_predict_job_t;

static int brain_threads_for(
    const brain_t *brain, size_t len, int max_threads);

static void *brain_predict_run(void *arg)
{
    brain_predict_job_t *job = arg;
    const brain_t *brain = job->brain;
    brain_workspace_t *ws = brain_workspace_create_infer(brain, BRAIN_CHUNK);
    const brain_buffers_t *last;
    size_t rows;

    if (!ws) {
        job->failed = 1;
        return NULL;
    }
    last = &ws->layers[brain->nb_layers - 1];
    for (size_t k = 0; k < job->count; k += rows) {
        rows = job->count - k < BRAIN_CHUNK ? job->count - k : BRAIN_CHUNK;
        memcpy(ws->input, job->inputs + k * brain->input_dim,
            rows * brain->input_dim * sizeof(float));
        brain_batch_forward(brain, ws, rows);
        memcpy(job->outputs + k * brain->output_dim, last->a,
            rows * brain->output_dim * sizeof(float));
    }
    brain_workspace_free(ws);
    return NULL;
}

int brain_predict_batch(const brain_t *brain, const float *inputs, size_t n,
    float *outputs, int max_threads)
{
    brain_predict_job_t jobs[BRAIN_MAX_THREADS];
    pthread_t threads[BRAIN_MAX_THREADS];
    int started[BRAIN_MAX_THREADS] = {0};
    size_t used;
    size_t base;
    size_t extra;
    size_t offset = 0;
    int failed = 0;

    if (!brain || !inputs || !outputs ||
        n > SIZE_MAX / brain->input_dim || n > SIZE_MAX / brain->output_dim) {
        brain_set_error("invalid argument");
        return -1;
    }
    if (n == 0)
        return 0;
    used = (size_t)brain_threads_for(brain, n, max_threads);
    base = n / used;
    extra = n % used;
    for (size_t i = 0; i < used; i++) {
        jobs[i].brain = brain;
        jobs[i].inputs = inputs + offset * brain->input_dim;
        jobs[i].outputs = outputs + offset * brain->output_dim;
        jobs[i].count = base + (i < extra ? 1 : 0);
        jobs[i].failed = 0;
        offset += jobs[i].count;
    }
    for (size_t i = 1; i < used; i++)
        started[i] = pthread_create(
            &threads[i], NULL, brain_predict_run, &jobs[i]) == 0;
    brain_predict_run(&jobs[0]);
    for (size_t i = 1; i < used; i++) {
        if (started[i])
            pthread_join(threads[i], NULL);
        else
            brain_predict_run(&jobs[i]);
    }
    for (size_t i = 0; i < used; i++)
        failed |= jobs[i].failed;
    if (failed)
        brain_set_error("out of memory");
    return failed ? -1 : 0;
}

typedef struct {
    const brain_t *brain;
    const brain_dataset_t *data;
    const size_t *order;
    brain_workspace_t *ws;
    size_t count;
} brain_job_t;

typedef struct brain_trainer brain_trainer_t;

typedef struct {
    brain_trainer_t *trainer;
    int index;
} brain_worker_t;

typedef struct {
    float *mw;
    float *vw;
    float *mb;
    float *vb;
} brain_moments_t;

struct brain_trainer {
    brain_t *brain;
    const brain_dataset_t *data;
    size_t *order;
    int nt;
    brain_workspace_t **ws;
    brain_job_t *jobs;
    pthread_t *threads;
    brain_worker_t *workers;
    int nworkers;
    int pool_ready;
    pthread_mutex_t lock;
    pthread_cond_t wake;
    pthread_cond_t done;
    unsigned generation;
    int used;
    int pending;
    int stop;
    const brain_train_cfg_t *cfg;
    brain_moments_t *moments;
    float *moments_arena;
    size_t step;
    int diverged;
    size_t ntrain;
    size_t nval;
    float *best;
};

static void brain_grads_clear(const brain_t *brain, brain_workspace_t *ws)
{
    for (size_t i = 0; i < brain->nb_layers; i++) {
        memset(ws->layers[i].dw, 0,
            brain->layers[i].in_dim * brain->layers[i].out_dim * sizeof(float));
        memset(ws->layers[i].db, 0, brain->layers[i].out_dim * sizeof(float));
    }
}

static void brain_job_run(brain_job_t *job)
{
    const brain_dataset_t *data = job->data;
    const float *input;
    size_t rows;
    size_t idx;

    job->ws->loss = 0.0;
    for (size_t k = 0; k < job->count; k += rows) {
        rows = job->count - k < BRAIN_CHUNK ? job->count - k : BRAIN_CHUNK;
        if (rows == 1) {
            idx = job->order[k];
            input = data->inputs + idx * data->input_dim;
            brain_forward(job->brain, job->ws, input);
            brain_backward(job->brain, job->ws, input,
                data->targets + idx * data->output_dim);
            continue;
        }
        for (size_t r = 0; r < rows; r++) {
            idx = job->order[k + r];
            memcpy(job->ws->input + r * data->input_dim,
                data->inputs + idx * data->input_dim,
                data->input_dim * sizeof(float));
        }
        brain_batch_forward(job->brain, job->ws, rows);
        brain_batch_output_delta(
            job->brain, job->ws, data, job->order + k, rows);
        brain_backprop(job->brain, job->ws, job->ws->input, rows);
    }
}

static void *brain_worker_main(void *arg)
{
    brain_worker_t *self = arg;
    brain_trainer_t *t = self->trainer;
    unsigned seen = 0;

    pthread_mutex_lock(&t->lock);
    for (;;) {
        while (!t->stop && t->generation == seen)
            pthread_cond_wait(&t->wake, &t->lock);
        if (t->stop)
            break;
        seen = t->generation;
        if (self->index >= t->used)
            continue;
        pthread_mutex_unlock(&t->lock);
        brain_grads_clear(t->brain, t->jobs[self->index].ws);
        brain_job_run(&t->jobs[self->index]);
        pthread_mutex_lock(&t->lock);
        if (--t->pending == 0)
            pthread_cond_signal(&t->done);
    }
    pthread_mutex_unlock(&t->lock);
    return NULL;
}

static int brain_threads_for(
    const brain_t *brain, size_t len, int max_threads)
{
    size_t n = max_threads < 1 ? 1 : (size_t)max_threads;
    size_t by_work = brain_mul(len, brain->nb_weights) / BRAIN_PAR_GRAIN;

    if (n > BRAIN_MAX_THREADS)
        n = BRAIN_MAX_THREADS;
    if (n > len)
        n = len;
    if (n > by_work)
        n = by_work;
    return n < 1 ? 1 : (int)n;
}

static int brain_pool_init(brain_trainer_t *t)
{
    if (pthread_mutex_init(&t->lock, NULL) != 0)
        return -1;
    if (pthread_cond_init(&t->wake, NULL) == 0) {
        if (pthread_cond_init(&t->done, NULL) == 0)
            return 0;
        pthread_cond_destroy(&t->wake);
    }
    pthread_mutex_destroy(&t->lock);
    return -1;
}

static void brain_pool_start(brain_trainer_t *t)
{
    if (t->nt < 2 || brain_pool_init(t) != 0)
        return;
    t->pool_ready = 1;
    for (int i = 1; i < t->nt; i++) {
        t->workers[i].trainer = t;
        t->workers[i].index = i;
        if (pthread_create(
                &t->threads[i], NULL, brain_worker_main, &t->workers[i]) != 0)
            break;
        t->nworkers++;
    }
}

static void brain_pool_stop(brain_trainer_t *t)
{
    if (!t->pool_ready)
        return;
    pthread_mutex_lock(&t->lock);
    t->stop = 1;
    pthread_cond_broadcast(&t->wake);
    pthread_mutex_unlock(&t->lock);
    for (int i = 1; i <= t->nworkers; i++)
        pthread_join(t->threads[i], NULL);
    pthread_cond_destroy(&t->done);
    pthread_cond_destroy(&t->wake);
    pthread_mutex_destroy(&t->lock);
}

static void brain_trainer_free(brain_trainer_t *t)
{
    if (t->ws)
        for (int i = 0; i < t->nt; i++)
            brain_workspace_free(t->ws[i]);
    free(t->ws);
    free(t->jobs);
    free(t->threads);
    free(t->workers);
    free(t->order);
    free(t->moments_arena);
    free(t->best);
    free(t->moments);
}

static int brain_moments_alloc(brain_trainer_t *t)
{
    const brain_t *brain = t->brain;
    const brain_layer_t *layer;
    size_t total = 0;
    size_t nw;
    float *cursor;

    if (t->cfg->optimizer == BRAIN_OPT_SGD)
        return 0;
    t->moments = calloc(brain->nb_layers, sizeof(*t->moments));
    if (!t->moments)
        return -1;
    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer = &brain->layers[l];
        nw = brain_mul(layer->in_dim, layer->out_dim);
        total = brain_add(total, brain_mul(2, brain_pad(nw)));
        total = brain_add(total, brain_mul(2, brain_pad(layer->out_dim)));
    }
    t->moments_arena = brain_arena_alloc(total);
    if (!t->moments_arena)
        return -1;
    cursor = t->moments_arena;
    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer = &brain->layers[l];
        nw = brain_mul(layer->in_dim, layer->out_dim);
        t->moments[l].mw = cursor;
        cursor += brain_pad(nw);
        t->moments[l].vw = cursor;
        cursor += brain_pad(nw);
        t->moments[l].mb = cursor;
        cursor += brain_pad(layer->out_dim);
        t->moments[l].vb = cursor;
        cursor += brain_pad(layer->out_dim);
    }
    return 0;
}

static size_t brain_params_count(const brain_t *brain)
{
    size_t total = 0;

    for (size_t l = 0; l < brain->nb_layers; l++)
        total += brain->layers[l].in_dim * brain->layers[l].out_dim +
            brain->layers[l].out_dim;
    return total;
}

static int brain_trainer_alloc(brain_trainer_t *t)
{
    size_t n = (size_t)t->nt;

    t->order = calloc(t->data->nb_samples, sizeof(size_t));
    t->ws = calloc(n, sizeof(*t->ws));
    t->jobs = calloc(n, sizeof(*t->jobs));
    t->threads = calloc(n, sizeof(*t->threads));
    t->workers = calloc(n, sizeof(*t->workers));
    if (!t->order || !t->ws || !t->jobs || !t->threads || !t->workers)
        return -1;
    for (int i = 0; i < t->nt; i++) {
        t->ws[i] = brain_workspace_create_rows(t->brain, BRAIN_CHUNK);
        if (!t->ws[i])
            return -1;
        t->ws[i]->loss_kind = t->cfg->loss;
    }
    for (size_t k = 0; k < t->data->nb_samples; k++)
        t->order[k] = k;
    if (t->nval) {
        t->best = malloc(brain_params_count(t->brain) * sizeof(float));
        if (!t->best)
            return -1;
    }
    return brain_moments_alloc(t);
}

static void brain_shuffle(size_t *order, size_t n, uint32_t *rng)
{
    size_t j;
    size_t tmp;

    for (size_t i = n; i > 1; i--) {
        j = brain_rand_next(rng) % i;
        tmp = order[i - 1];
        order[i - 1] = order[j];
        order[j] = tmp;
    }
}

static int brain_split_batch(brain_trainer_t *t, size_t start, size_t len)
{
    size_t used = (size_t)brain_threads_for(t->brain, len, t->nworkers + 1);
    size_t base = len / used;
    size_t extra = len % used;
    size_t offset = start;

    for (size_t i = 0; i < used; i++) {
        t->jobs[i].brain = t->brain;
        t->jobs[i].data = t->data;
        t->jobs[i].ws = t->ws[i];
        t->jobs[i].order = t->order + offset;
        t->jobs[i].count = base + (i < extra ? 1 : 0);
        offset += t->jobs[i].count;
    }
    return (int)used;
}

static void brain_run_jobs(brain_trainer_t *t, int used)
{
    if (used > 1) {
        pthread_mutex_lock(&t->lock);
        t->used = used;
        t->pending = used - 1;
        t->generation++;
        pthread_cond_broadcast(&t->wake);
        pthread_mutex_unlock(&t->lock);
    }
    brain_job_run(&t->jobs[0]);
    if (used > 1) {
        pthread_mutex_lock(&t->lock);
        while (t->pending > 0)
            pthread_cond_wait(&t->done, &t->lock);
        pthread_mutex_unlock(&t->lock);
    }
}

static void brain_add_grads(const brain_layer_t *layer, brain_buffers_t *dst,
    const brain_buffers_t *src)
{
    brain_axpy(dst->dw, src->dw, 1.0f, layer->in_dim * layer->out_dim);
    brain_axpy(dst->db, src->db, 1.0f, layer->out_dim);
}

typedef struct {
    brain_optimizer_t kind;
    float lr;
    float decay;
    float momentum;
    float beta1;
    float beta2;
    float epsilon;
    float corr1;
    float corr2;
} brain_step_t;

static brain_step_t brain_step_plan(
    const brain_train_cfg_t *cfg, size_t epoch, size_t step)
{
    brain_step_t s;
    float b1 = cfg->beta1 == 0.0f ? 0.9f : cfg->beta1;
    float b2 = cfg->beta2 == 0.0f ? 0.999f : cfg->beta2;

    s.kind = cfg->optimizer;
    s.lr = brain_lr_at(cfg, epoch);
    s.decay = s.lr * cfg->weight_decay;
    s.momentum = cfg->momentum == 0.0f ? 0.9f : cfg->momentum;
    s.beta1 = b1;
    s.beta2 = b2;
    s.epsilon = cfg->epsilon == 0.0f ? 1e-8f : cfg->epsilon;
    s.corr1 = (float)(1.0 / (1.0 - pow((double)b1, (double)step)));
    s.corr2 = (float)(1.0 / (1.0 - pow((double)b2, (double)step)));
    return s;
}

static void brain_update(float *p, float *g, float *m, float *v, size_t n,
    const brain_step_t *s, float decay)
{
    switch (s->kind) {
    case BRAIN_OPT_MOMENTUM:
        for (size_t k = 0; k < n; k++) {
            m[k] = s->momentum * m[k] + g[k];
            p[k] -= decay * p[k] + s->lr * m[k];
            g[k] = 0.0f;
        }
        break;
    case BRAIN_OPT_ADAM:
        for (size_t k = 0; k < n; k++) {
            m[k] = s->beta1 * m[k] + (1.0f - s->beta1) * g[k];
            v[k] = s->beta2 * v[k] + (1.0f - s->beta2) * g[k] * g[k];
            p[k] -= decay * p[k] + s->lr * (m[k] * s->corr1) /
                (sqrtf(v[k] * s->corr2) + s->epsilon);
            g[k] = 0.0f;
        }
        break;
    case BRAIN_OPT_SGD:
    default:
        for (size_t k = 0; k < n; k++) {
            p[k] -= decay * p[k] + s->lr * g[k];
            g[k] = 0.0f;
        }
        break;
    }
}

static void brain_grads_scale(
    const brain_t *brain, brain_workspace_t *ws, float scale)
{
    for (size_t l = 0; l < brain->nb_layers; l++) {
        size_t nw = brain->layers[l].in_dim * brain->layers[l].out_dim;

        for (size_t k = 0; k < nw; k++)
            ws->layers[l].dw[k] *= scale;
        for (size_t k = 0; k < brain->layers[l].out_dim; k++)
            ws->layers[l].db[k] *= scale;
    }
}

static double brain_grads_norm2(const brain_t *brain, brain_workspace_t *ws)
{
    double sum = 0.0;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        size_t nw = brain->layers[l].in_dim * brain->layers[l].out_dim;

        for (size_t k = 0; k < nw; k++)
            sum += (double)ws->layers[l].dw[k] * ws->layers[l].dw[k];
        for (size_t k = 0; k < brain->layers[l].out_dim; k++)
            sum += (double)ws->layers[l].db[k] * ws->layers[l].db[k];
    }
    return sum;
}

static double brain_finish_batch(
    brain_trainer_t *t, int used, size_t len, size_t epoch)
{
    const brain_t *brain = t->brain;
    brain_workspace_t *grads = t->ws[0];
    brain_step_t s;
    brain_moments_t *mom;
    double loss = t->ws[0]->loss;
    double norm;
    size_t nw;

    for (int i = 1; i < used; i++) {
        loss += t->ws[i]->loss;
        for (size_t l = 0; l < brain->nb_layers; l++)
            brain_add_grads(&brain->layers[l], &grads->layers[l],
                &t->ws[i]->layers[l]);
    }
    if (!isfinite(loss)) {
        t->diverged = 1;
        return loss;
    }
    brain_grads_scale(brain, grads, 1.0f / (float)len);
    if (t->cfg->clip_norm > 0.0f) {
        norm = sqrt(brain_grads_norm2(brain, grads));
        if (!isfinite(norm)) {
            t->diverged = 1;
            return loss;
        }
        if (norm > t->cfg->clip_norm)
            brain_grads_scale(brain, grads, (float)(t->cfg->clip_norm / norm));
    }
    s = brain_step_plan(t->cfg, epoch, ++t->step);
    for (size_t l = 0; l < brain->nb_layers; l++) {
        const brain_layer_t *layer = &brain->layers[l];

        mom = t->moments ? &t->moments[l] : NULL;
        nw = layer->in_dim * layer->out_dim;
        brain_update(layer->w, grads->layers[l].dw, mom ? mom->mw : NULL,
            mom ? mom->vw : NULL, nw, &s, s.decay);
        brain_update(layer->b, grads->layers[l].db, mom ? mom->mb : NULL,
            mom ? mom->vb : NULL, layer->out_dim, &s, 0.0f);
    }
    return loss;
}

static void brain_params_copy(const brain_t *brain, float *dst, int restore)
{
    size_t nw;
    size_t nb;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        nw = brain->layers[l].in_dim * brain->layers[l].out_dim;
        nb = brain->layers[l].out_dim;
        if (restore) {
            memcpy(brain->layers[l].w, dst, nw * sizeof(float));
            memcpy(brain->layers[l].b, dst + nw, nb * sizeof(float));
        } else {
            memcpy(dst, brain->layers[l].w, nw * sizeof(float));
            memcpy(dst + nw, brain->layers[l].b, nb * sizeof(float));
        }
        dst += nw + nb;
    }
}

static double brain_eval_loss(brain_trainer_t *t, const size_t *idx, size_t count)
{
    const brain_t *brain = t->brain;
    brain_workspace_t *ws = t->ws[0];
    const brain_buffers_t *last = &ws->layers[brain->nb_layers - 1];
    brain_activation_t act = brain->layers[brain->nb_layers - 1].activation;
    size_t in = brain->input_dim;
    size_t out = brain->output_dim;
    size_t rows;
    double sum = 0.0;

    for (size_t k = 0; k < count; k += rows) {
        rows = count - k < BRAIN_CHUNK ? count - k : BRAIN_CHUNK;
        for (size_t r = 0; r < rows; r++)
            memcpy(ws->input + r * in, t->data->inputs + idx[k + r] * in,
                in * sizeof(float));
        brain_batch_forward(brain, ws, rows);
        for (size_t r = 0; r < rows; r++)
            sum += brain_sample_loss(t->cfg->loss, act, last->a + r * out,
                t->data->targets + idx[k + r] * out, out);
    }
    return sum / (double)count;
}

static int brain_epoch_end(brain_trainer_t *t, const brain_train_cfg_t *cfg,
    size_t epoch, double train_loss, double val_loss, FILE *log)
{
    brain_epoch_info_t info = {
        .epoch = epoch,
        .learning_rate = brain_lr_at(cfg, epoch),
        .train_loss = (float)train_loss,
        .val_loss = (float)val_loss,
        .has_validation = t->nval > 0,
    };

    if (log && t->nval)
        fprintf(log, "%zu %f %f\n", epoch, train_loss, val_loss);
    else if (log)
        fprintf(log, "%zu %f\n", epoch, train_loss);
    return cfg->on_epoch ? cfg->on_epoch(&info, cfg->user) : 0;
}

static double brain_train_epoch(
    brain_trainer_t *t, size_t batch, size_t epoch, uint32_t *rng)
{
    double loss = 0.0;
    size_t len;
    int used;

    brain_shuffle(t->order, t->ntrain, rng);
    for (size_t start = 0; start < t->ntrain; start += batch) {
        len = t->ntrain - start < batch ? t->ntrain - start : batch;
        used = brain_split_batch(t, start, len);
        brain_run_jobs(t, used);
        loss += brain_finish_batch(t, used, len, epoch);
        if (t->diverged)
            return 0.0;
    }
    return loss / (double)t->ntrain;
}

static float brain_run_epochs(
    brain_trainer_t *t, const brain_train_cfg_t *cfg, size_t batch, FILE *log)
{
    uint32_t rng = cfg->seed ? cfg->seed : 0x2545F491u;
    double last = 0.0;
    double val = 0.0;
    double best = INFINITY;
    size_t stale = 0;
    int stop;

    if (t->nval)
        brain_shuffle(t->order, t->data->nb_samples, &rng);
    for (size_t epoch = 1; epoch <= cfg->epochs; epoch++) {
        last = brain_train_epoch(t, batch, epoch, &rng);
        if (t->diverged)
            return 0.0f;
        if (t->nval)
            val = brain_eval_loss(t, t->order + t->ntrain, t->nval);
        if (!isfinite(last) || !isfinite(val)) {
            t->diverged = 1;
            return 0.0f;
        }
        if (t->best && val < best) {
            best = val;
            stale = 0;
            brain_params_copy(t->brain, t->best, 0);
        } else if (t->best) {
            stale++;
        }
        stop = brain_epoch_end(t, cfg, epoch, last, val, log);
        if (stop || (t->best && cfg->patience && stale >= cfg->patience))
            break;
    }
    if (t->best && best < INFINITY)
        brain_params_copy(t->brain, t->best, 1);
    return (float)last;
}

static int brain_opt_args_valid(
    const brain_t *brain, const brain_train_cfg_t *cfg)
{
    brain_activation_t out_act =
        brain->layers[brain->nb_layers - 1].activation;

    if ((unsigned)cfg->loss > BRAIN_LOSS_CROSS_ENTROPY) {
        brain_set_error("unknown loss");
        return 0;
    }
    if ((unsigned)cfg->optimizer > BRAIN_OPT_ADAM) {
        brain_set_error("unknown optimizer");
        return 0;
    }
    if (cfg->loss == BRAIN_LOSS_CROSS_ENTROPY &&
        out_act != BRAIN_ACT_SOFTMAX && out_act != BRAIN_ACT_SIGMOID) {
        brain_set_error(
            "cross-entropy needs a softmax or sigmoid output layer");
        return 0;
    }
    if (!(cfg->momentum >= 0.0f && cfg->momentum < 1.0f)) {
        brain_set_error("momentum must be in [0, 1)");
        return 0;
    }
    if (!(cfg->beta1 >= 0.0f && cfg->beta1 < 1.0f)) {
        brain_set_error("beta1 must be in [0, 1)");
        return 0;
    }
    if (!(cfg->beta2 >= 0.0f && cfg->beta2 < 1.0f)) {
        brain_set_error("beta2 must be in [0, 1)");
        return 0;
    }
    if (!(cfg->epsilon >= 0.0f && isfinite(cfg->epsilon))) {
        brain_set_error("epsilon must be finite and not negative");
        return 0;
    }
    if (!(cfg->weight_decay >= 0.0f && isfinite(cfg->weight_decay))) {
        brain_set_error("weight_decay must be finite and not negative");
        return 0;
    }
    if (!(cfg->lr_decay >= 0.0f && cfg->lr_decay <= 1.0f)) {
        brain_set_error("lr_decay must be in [0, 1]");
        return 0;
    }
    if (!(cfg->clip_norm >= 0.0f && isfinite(cfg->clip_norm))) {
        brain_set_error("clip_norm must be finite and not negative");
        return 0;
    }
    return 1;
}

static int brain_train_args_valid(const brain_t *brain,
    const brain_dataset_t *data, const brain_train_cfg_t *cfg)
{
    if (!brain || !data || !cfg || !data->inputs || !data->targets) {
        brain_set_error("invalid argument");
        return 0;
    }
    if (!brain_opt_args_valid(brain, cfg))
        return 0;
    if (!(cfg->validation_split >= 0.0f && cfg->validation_split < 1.0f)) {
        brain_set_error("validation_split must be in [0, 1)");
        return 0;
    }
    if (data->nb_samples > 0 && data->input_dim == brain->input_dim &&
        data->output_dim == brain->output_dim &&
        data->nb_samples <= SIZE_MAX / data->input_dim &&
        data->nb_samples <= SIZE_MAX / data->output_dim)
        return 1;
    brain_set_error("dataset does not match the network");
    return 0;
}

static void brain_split_validation(
    brain_trainer_t *t, const brain_train_cfg_t *cfg)
{
    size_t n = t->data->nb_samples;

    t->nval = (size_t)((double)n * (double)cfg->validation_split);
    if (t->nval >= n)
        t->nval = n - 1;
    t->ntrain = n - t->nval;
}

int brain_train(brain_t *brain, const brain_dataset_t *dataset,
    const brain_train_cfg_t *cfg, float *final_loss)
{
    brain_trainer_t t = {0};
    FILE *log = NULL;
    size_t batch;
    float loss = 0.0f;
    int status;

    if (!brain_train_args_valid(brain, dataset, cfg))
        return -1;
    t.brain = brain;
    t.data = dataset;
    t.cfg = cfg;
    brain_split_validation(&t, cfg);
    batch = cfg->batch_size;
    if (batch == 0 || batch > t.ntrain)
        batch = t.ntrain;
    if (cfg->log_path && !(log = fopen(cfg->log_path, "a"))) {
        brain_set_error("cannot open log file");
        return -1;
    }
    t.nt = brain_threads_for(brain, batch, cfg->max_threads);
    status = brain_trainer_alloc(&t);
    if (status != 0) {
        brain_set_error("out of memory");
    } else {
        brain_pool_start(&t);
        loss = brain_run_epochs(&t, cfg, batch, log);
        brain_pool_stop(&t);
        if (t.diverged) {
            brain_set_error("loss diverged (NaN or Inf)");
            status = -1;
        }
    }
    brain_trainer_free(&t);
    if (log)
        fclose(log);
    if (status == 0 && final_loss)
        *final_loss = loss;
    return status;
}

static const char BRAIN_MAGIC[4] = {'B', 'R', 'A', 'I'};

static uint32_t brain_crc32(uint32_t crc, const unsigned char *p, size_t n)
{
    crc = ~crc;
    for (size_t i = 0; i < n; i++) {
        crc ^= p[i];
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

static uint32_t brain_bits(float v)
{
    uint32_t u;

    memcpy(&u, &v, sizeof(u));
    return u;
}

static float brain_float(uint32_t u)
{
    float v;

    memcpy(&v, &u, sizeof(v));
    return v;
}

static uint16_t brain_f32_to_f16(float value)
{
    uint32_t bits = brain_bits(value);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t man = bits & 0x7FFFFFu;
    int32_t e = (int32_t)exp - 127 + 15;
    uint32_t half;
    uint32_t rem;
    int shift;

    if (exp == 0xFFu)
        return (uint16_t)(sign | 0x7C00u | (man ? 0x200u | (man >> 13) : 0u));
    if (e >= 31)
        return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10)
            return (uint16_t)sign;
        man |= 0x800000u;
        shift = 14 - e;
        half = man >> shift;
        rem = man & ((1u << shift) - 1u);
        if (rem > (1u << (shift - 1)) ||
            (rem == (1u << (shift - 1)) && (half & 1u)))
            half++;
        return (uint16_t)(sign | half);
    }
    half = (uint32_t)e << 10 | man >> 13;
    rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u)))
        half++;
    return (uint16_t)(sign | half);
}

static float brain_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    float v;

    if (exp == 0x1Fu)
        return brain_float(sign | 0x7F800000u | man << 13);
    if (exp == 0) {
        v = ldexpf((float)man, -24);
        return sign ? -v : v;
    }
    return brain_float(sign | (exp + 112u) << 23 | man << 13);
}

static int brain_i8_scale(const float *v, size_t n, float *scale)
{
    float peak = 0.0f;

    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i])) {
            brain_set_error("non-finite weight cannot be saved as int8");
            return -1;
        }
        if (fabsf(v[i]) > peak)
            peak = fabsf(v[i]);
    }
    *scale = peak / 127.0f;
    return 0;
}

static int8_t brain_i8_quantize(float v, float scale)
{
    float q;

    if (scale == 0.0f)
        return 0;
    q = roundf(v / scale);
    if (q > 127.0f)
        q = 127.0f;
    if (q < -127.0f)
        q = -127.0f;
    return (int8_t)q;
}

typedef struct {
    FILE *f;
    uint32_t crc;
} brain_sink_t;

static int brain_put(brain_sink_t *s, const void *p, size_t n)
{
    if (fwrite(p, 1, n, s->f) != n) {
        brain_set_error("short write");
        return -1;
    }
    s->crc = brain_crc32(s->crc, p, n);
    return 0;
}

static int brain_put_u16(brain_sink_t *s, uint16_t v)
{
    unsigned char b[2] = {(unsigned char)v, (unsigned char)(v >> 8)};

    return brain_put(s, b, sizeof(b));
}

static int brain_put_u32(brain_sink_t *s, uint32_t v)
{
    unsigned char b[4] = {
        (unsigned char)v,
        (unsigned char)(v >> 8),
        (unsigned char)(v >> 16),
        (unsigned char)(v >> 24),
    };

    return brain_put(s, b, sizeof(b));
}

static int brain_read_u16(FILE *f, uint16_t *v)
{
    unsigned char b[2];

    if (fread(b, 1, 2, f) != 2)
        return -1;
    *v = (uint16_t)(b[0] | b[1] << 8);
    return 0;
}

static int brain_read_u32(FILE *f, uint32_t *v)
{
    unsigned char b[4];

    if (fread(b, 1, 4, f) != 4)
        return -1;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
        (uint32_t)b[3] << 24;
    return 0;
}

static int brain_put_array(brain_sink_t *s, const float *v, size_t n,
    brain_precision_t precision, float scale)
{
    int status = 0;

    for (size_t k = 0; k < n && status == 0; k++) {
        switch (precision) {
        case BRAIN_PREC_F16:
            status = brain_put_u16(s, brain_f32_to_f16(v[k]));
            break;
        case BRAIN_PREC_I8: {
            int8_t q = brain_i8_quantize(v[k], scale);

            status = brain_put(s, &q, 1);
            break;
        }
        default:
            status = brain_put_u32(s, brain_bits(v[k]));
            break;
        }
    }
    return status;
}

static int brain_write_layer(
    brain_sink_t *s, const brain_layer_t *layer, brain_precision_t precision)
{
    size_t nw = layer->in_dim * layer->out_dim;
    float sw = 0.0f;
    float sb = 0.0f;

    if (precision == BRAIN_PREC_I8 &&
        (brain_i8_scale(layer->w, nw, &sw) ||
            brain_i8_scale(layer->b, layer->out_dim, &sb) ||
            brain_put_u32(s, brain_bits(sw)) ||
            brain_put_u32(s, brain_bits(sb))))
        return -1;
    if (brain_put_array(s, layer->w, nw, precision, sw) ||
        brain_put_array(s, layer->b, layer->out_dim, precision, sb))
        return -1;
    return 0;
}

static int brain_write_header(
    const brain_t *brain, brain_sink_t *s, brain_precision_t precision)
{
    if (brain_put(s, BRAIN_MAGIC, 4) ||
        brain_put_u32(s, BRAIN_FILE_VERSION) ||
        brain_put_u32(s, (uint32_t)brain->nb_layers + 1) ||
        brain_put_u32(s, (uint32_t)precision))
        return -1;
    if (brain_put_u32(s, (uint32_t)brain->input_dim) || brain_put_u32(s, 0))
        return -1;
    for (size_t l = 0; l < brain->nb_layers; l++)
        if (brain_put_u32(s, (uint32_t)brain->layers[l].out_dim) ||
            brain_put_u32(s, (uint32_t)brain->layers[l].activation))
            return -1;
    return 0;
}

static int brain_write_params(
    brain_sink_t *s, const brain_t *brain, brain_precision_t precision)
{
    for (size_t l = 0; l < brain->nb_layers; l++)
        if (brain_write_layer(s, &brain->layers[l], precision) != 0)
            return -1;
    return 0;
}

static int brain_write_file(
    const brain_t *brain, const char *path, brain_precision_t precision)
{
    brain_sink_t s;
    uint32_t crc;
    int status = -1;

    s.f = fopen(path, "wb");
    if (!s.f) {
        brain_set_error("cannot open file for writing");
        return -1;
    }
    s.crc = 0;
    if (brain_write_header(brain, &s, precision) == 0 &&
        brain_write_params(&s, brain, precision) == 0)
        status = 0;
    crc = s.crc;
    if (status == 0 && brain_put_u32(&s, crc) != 0)
        status = -1;
    if (fclose(s.f) != 0 && status == 0) {
        brain_set_error("short write");
        status = -1;
    }
    return status;
}

int brain_save_as(const brain_t *brain, const char *path,
    brain_precision_t precision)
{
    static const char suffix[] = ".tmp";
    size_t len;
    char *tmp;
    int status;

    if (!brain || !path) {
        brain_set_error("invalid argument");
        return -1;
    }
    if ((unsigned)precision > (unsigned)BRAIN_PREC_I8) {
        brain_set_error("unknown precision");
        return -1;
    }
    len = strlen(path);
    tmp = malloc(len + sizeof(suffix));
    if (!tmp) {
        brain_set_error("out of memory");
        return -1;
    }
    memcpy(tmp, path, len);
    memcpy(tmp + len, suffix, sizeof(suffix));
    status = brain_write_file(brain, tmp, precision);
    if (status == 0 && rename(tmp, path) != 0) {
        brain_set_error("rename failed");
        status = -1;
    }
    if (status != 0)
        remove(tmp);
    free(tmp);
    return status;
}

int brain_save(const brain_t *brain, const char *path)
{
    return brain_save_as(brain, path, BRAIN_PREC_F32);
}

static int brain_read_specs(FILE *f, brain_layer_spec_t **specs,
    size_t *nb_specs, uint32_t *version, brain_precision_t *precision)
{
    char magic[4];
    uint32_t count;
    uint32_t size;
    uint32_t act;
    uint32_t prec = BRAIN_PREC_F32;

    if (fread(magic, 1, 4, f) != 4) {
        brain_set_error("truncated header");
        return -1;
    }
    if (memcmp(magic, BRAIN_MAGIC, 4) != 0) {
        brain_set_error("bad magic");
        return -1;
    }
    if (brain_read_u32(f, version) || brain_read_u32(f, &count)) {
        brain_set_error("truncated header");
        return -1;
    }
    if (*version != BRAIN_FILE_VERSION_1 && *version != BRAIN_FILE_VERSION) {
        brain_set_error("unsupported version");
        return -1;
    }
    if (count < 2 || count > BRAIN_MAX_LAYERS + 1) {
        brain_set_error("invalid layer count");
        return -1;
    }
    if (*version == BRAIN_FILE_VERSION && brain_read_u32(f, &prec)) {
        brain_set_error("truncated header");
        return -1;
    }
    if (prec > (uint32_t)BRAIN_PREC_I8) {
        brain_set_error("unknown precision");
        return -1;
    }
    *specs = calloc(count, sizeof(**specs));
    if (!*specs) {
        brain_set_error("out of memory");
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (brain_read_u32(f, &size) || brain_read_u32(f, &act)) {
            free(*specs);
            *specs = NULL;
            brain_set_error("truncated header");
            return -1;
        }
        if (act > (uint32_t)BRAIN_ACT_SOFTMAX) {
            free(*specs);
            *specs = NULL;
            brain_set_error("invalid activation");
            return -1;
        }
        (*specs)[i].size = size;
        (*specs)[i].activation = (brain_activation_t)act;
    }
    *nb_specs = count;
    *precision = (brain_precision_t)prec;
    return 0;
}

static int brain_read_array(FILE *f, float *v, size_t n,
    brain_precision_t precision, float scale)
{
    unsigned char byte;
    uint32_t u;
    uint16_t h;
    int q;

    for (size_t k = 0; k < n; k++) {
        switch (precision) {
        case BRAIN_PREC_F16:
            if (brain_read_u16(f, &h))
                goto short_read;
            v[k] = brain_f16_to_f32(h);
            break;
        case BRAIN_PREC_I8:
            if (fread(&byte, 1, 1, f) != 1)
                goto short_read;
            q = byte >= 128 ? (int)byte - 256 : (int)byte;
            if (q == -128) {
                brain_set_error("invalid int8 value");
                return -1;
            }
            v[k] = (float)q * scale;
            break;
        default:
            if (brain_read_u32(f, &u))
                goto short_read;
            v[k] = brain_float(u);
            break;
        }
    }
    return 0;
short_read:
    brain_set_error("short read");
    return -1;
}

static int brain_read_layer(
    FILE *f, brain_layer_t *layer, brain_precision_t precision)
{
    size_t nw = layer->in_dim * layer->out_dim;
    uint32_t sw_bits;
    uint32_t sb_bits;
    float sw = 0.0f;
    float sb = 0.0f;

    if (precision == BRAIN_PREC_I8) {
        if (brain_read_u32(f, &sw_bits) || brain_read_u32(f, &sb_bits)) {
            brain_set_error("short read");
            return -1;
        }
        sw = brain_float(sw_bits);
        sb = brain_float(sb_bits);
        if (!isfinite(sw) || sw < 0.0f || !isfinite(sb) || sb < 0.0f) {
            brain_set_error("invalid scale");
            return -1;
        }
    }
    if (brain_read_array(f, layer->w, nw, precision, sw) ||
        brain_read_array(f, layer->b, layer->out_dim, precision, sb))
        return -1;
    return 0;
}

static int brain_read_params(
    brain_t *brain, FILE *f, brain_precision_t precision)
{
    for (size_t l = 0; l < brain->nb_layers; l++)
        if (brain_read_layer(f, &brain->layers[l], precision) != 0)
            return -1;
    return 0;
}

static int brain_file_size(FILE *f, uint64_t *size)
{
    long end;

    if (fseek(f, 0, SEEK_END) != 0 || (end = ftell(f)) < 0 ||
        fseek(f, 0, SEEK_SET) != 0)
        return -1;
    *size = (uint64_t)end;
    return 0;
}

static uint64_t brain_file_bytes(const brain_layer_spec_t *specs,
    size_t nb_specs, uint32_t version, brain_precision_t precision)
{
    uint64_t total = sizeof(BRAIN_MAGIC) + 2 * sizeof(uint32_t) +
        (uint64_t)nb_specs * 2 * sizeof(uint32_t);
    uint64_t weights;
    uint64_t biases;

    if (version == BRAIN_FILE_VERSION)
        total += 2 * sizeof(uint32_t);
    for (size_t i = 0; i + 1 < nb_specs; i++) {
        weights = (uint64_t)specs[i].size * specs[i + 1].size;
        biases = specs[i + 1].size;
        switch (precision) {
        case BRAIN_PREC_F16:
            total += 2 * (weights + biases);
            break;
        case BRAIN_PREC_I8:
            total += 2 * sizeof(float) + weights + biases;
            break;
        default:
            total += sizeof(float) * (weights + biases);
            break;
        }
    }
    return total;
}

static int brain_check_crc(FILE *f, uint64_t size)
{
    unsigned char buf[4096];
    uint64_t left = size - 4;
    uint32_t crc = 0;
    uint32_t stored;
    size_t n;

    if (fseek(f, 0, SEEK_SET) != 0)
        return -1;
    while (left > 0) {
        n = left < sizeof(buf) ? (size_t)left : sizeof(buf);
        if (fread(buf, 1, n, f) != n)
            return -1;
        crc = brain_crc32(crc, buf, n);
        left -= n;
    }
    if (brain_read_u32(f, &stored))
        return -1;
    return stored == crc ? 0 : -1;
}

static brain_t *brain_load_file(FILE *f)
{
    brain_layer_spec_t *specs = NULL;
    brain_t *brain = NULL;
    size_t nb_specs = 0;
    uint32_t version = 0;
    brain_precision_t precision = BRAIN_PREC_F32;
    uint64_t size = 0;
    long body;

    if (brain_file_size(f, &size) != 0) {
        brain_set_error("cannot read file size");
        return NULL;
    }
    if (brain_read_specs(f, &specs, &nb_specs, &version, &precision) != 0)
        return NULL;
    body = ftell(f);
    if (!brain_specs_valid(specs, nb_specs)) {
        brain_set_error("invalid layer spec");
        free(specs);
        return NULL;
    }
    if (size != brain_file_bytes(specs, nb_specs, version, precision)) {
        brain_set_error("size mismatch");
        free(specs);
        return NULL;
    }
    if (version == BRAIN_FILE_VERSION && brain_check_crc(f, size) != 0) {
        brain_set_error("checksum mismatch");
        free(specs);
        return NULL;
    }
    if (body < 0 || fseek(f, body, SEEK_SET) != 0) {
        brain_set_error("cannot seek");
        free(specs);
        return NULL;
    }
    brain = brain_new(specs, nb_specs);
    free(specs);
    if (!brain) {
        brain_set_error("out of memory");
        return NULL;
    }
    if (brain_read_params(brain, f, precision) != 0) {
        brain_free(brain);
        return NULL;
    }
    return brain;
}

brain_t *brain_load(const char *path)
{
    brain_t *brain;
    FILE *f;

    if (!path) {
        brain_set_error("invalid argument");
        return NULL;
    }
    f = fopen(path, "rb");
    if (!f) {
        brain_set_error("cannot open file");
        return NULL;
    }
    brain = brain_load_file(f);
    fclose(f);
    return brain;
}

#endif
#endif
