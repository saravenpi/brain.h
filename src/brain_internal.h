#pragma once
#include "brain.h"

#define BRAIN_ALIGN 64
#define BRAIN_MAX_LAYERS 1024
#define BRAIN_MAX_SIZE 65536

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
    double loss;
} brain_workspace_t;

struct brain {
    size_t input_dim;
    size_t output_dim;
    size_t nb_layers;
    brain_layer_t *layers;
    float *arena;
    brain_workspace_t *infer;
};

size_t brain_pad(size_t floats);
float *brain_arena_alloc(size_t floats);
uint32_t brain_rand_next(uint32_t *state);

brain_workspace_t *brain_workspace_create(const brain_t *brain);
void brain_workspace_free(brain_workspace_t *ws);
void brain_workspace_reset(const brain_t *brain, brain_workspace_t *ws);

void brain_act_apply(
    brain_activation_t act, const float *z, float *a, size_t n);
void brain_act_grad(brain_activation_t act, const float *z, const float *a,
    float *delta, size_t n);

void brain_forward(
    const brain_t *brain, brain_workspace_t *ws, const float *input);
void brain_backward(const brain_t *brain, brain_workspace_t *ws,
    const float *input, const float *target);
