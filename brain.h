/*
 * Made by saravenpi 2024
 * project: brain.h
 * file: brain.h
 */

#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct brain brain_t;

typedef enum {
    BRAIN_ACT_LINEAR = 0,
    BRAIN_ACT_SIGMOID,
    BRAIN_ACT_RELU,
    BRAIN_ACT_LEAKY_RELU,
    BRAIN_ACT_TANH,
} brain_activation_t;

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

typedef struct {
    size_t epochs;
    size_t batch_size;
    float learning_rate;
    int max_threads;
    const char *log_path;
} brain_train_cfg_t;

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
 * Mini-batch gradient descent on the loss 0.5 * sum((output - target)^2),
 * averaged over the samples. Samples are reshuffled every epoch. Each batch
 * is split across up to max_threads threads, each with its own workspace.
 * batch_size 0 (or above nb_samples) means full batch; max_threads below 1
 * means 1. When log_path is set, "epoch loss" lines are appended to it.
 * final_loss may be NULL. Returns 0 on success, -1 on invalid arguments, a
 * dimension mismatch, an allocation failure or a log file that cannot be
 * opened.
 */
int brain_train(brain_t *brain, const brain_dataset_t *dataset,
    const brain_train_cfg_t *cfg, float *final_loss);

/* Little-endian binary format: header, layer specs, then w and b per layer. */
int brain_save(const brain_t *brain, const char *path);

/* Returns NULL when the file is missing, truncated or malformed. */
brain_t *brain_load(const char *path);
