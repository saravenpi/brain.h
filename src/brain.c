/*
* Made by saravenpi 2024
* project: brain.h
* file: brain.c
*/

#include "brain_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

size_t brain_pad(size_t floats)
{
    return (floats + 15) & ~(size_t)15;
}

float *brain_arena_alloc(size_t floats)
{
    size_t bytes = brain_pad(floats) * sizeof(float);
    float *arena = aligned_alloc(BRAIN_ALIGN, bytes);

    if (arena)
        memset(arena, 0, bytes);
    return arena;
}

uint32_t brain_rand_next(uint32_t *state)
{
    uint32_t x = *state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static int specs_valid(const brain_layer_spec_t *specs, size_t nb_specs)
{
    if (!specs || nb_specs < 2 || nb_specs > BRAIN_MAX_LAYERS)
        return 0;
    for (size_t i = 0; i < nb_specs; i++) {
        if (specs[i].size == 0 || specs[i].size > BRAIN_MAX_SIZE)
            return 0;
        if (i > 0 && (unsigned)specs[i].activation > BRAIN_ACT_TANH)
            return 0;
    }
    return 1;
}

static int brain_alloc(brain_t *brain, const brain_layer_spec_t *specs)
{
    size_t total = 0;
    float *cursor;

    brain->layers = calloc(brain->nb_layers, sizeof(brain_layer_t));
    if (!brain->layers)
        return -1;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        brain->layers[i].in_dim = specs[i].size;
        brain->layers[i].out_dim = specs[i + 1].size;
        brain->layers[i].activation = specs[i + 1].activation;
        total += brain_pad(specs[i].size * specs[i + 1].size);
        total += brain_pad(specs[i + 1].size);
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
    brain->infer = brain_workspace_create(brain);
    return brain->infer ? 0 : -1;
}

brain_t *brain_create(const brain_layer_spec_t *specs, size_t nb_specs)
{
    brain_t *brain;

    if (!specs_valid(specs, nb_specs))
        return NULL;
    brain = calloc(1, sizeof(*brain));
    if (!brain)
        return NULL;
    brain->input_dim = specs[0].size;
    brain->output_dim = specs[nb_specs - 1].size;
    brain->nb_layers = nb_specs - 1;
    if (brain_alloc(brain, specs) != 0) {
        brain_free(brain);
        return NULL;
    }
    brain_randomize(brain, (uint32_t)time(NULL) ^ (uint32_t)(uintptr_t)brain);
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

static float weight_limit(const brain_layer_t *layer)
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

    for (size_t i = 0; i < brain->nb_layers; i++) {
        limit = weight_limit(&brain->layers[i]);
        count = brain->layers[i].in_dim * brain->layers[i].out_dim;
        for (size_t k = 0; k < count; k++)
            brain->layers[i].w[k] =
                limit * ((float)(brain_rand_next(&state) >> 8) / 8388608.0f - 1.0f);
        memset(brain->layers[i].b, 0, brain->layers[i].out_dim * sizeof(float));
    }
}

size_t brain_input_dim(const brain_t *brain)
{
    return brain->input_dim;
}

size_t brain_output_dim(const brain_t *brain)
{
    return brain->output_dim;
}

void brain_predict(brain_t *brain, const float *input, float *output)
{
    const brain_buffers_t *last = &brain->infer->layers[brain->nb_layers - 1];

    brain_forward(brain, brain->infer, input);
    memcpy(output, last->a, brain->output_dim * sizeof(float));
}

brain_workspace_t *brain_workspace_create(const brain_t *brain)
{
    brain_workspace_t *ws = calloc(1, sizeof(*ws));
    size_t total = 0;
    float *cursor;

    if (!ws)
        return NULL;
    ws->layers = calloc(brain->nb_layers, sizeof(brain_buffers_t));
    if (!ws->layers) {
        free(ws);
        return NULL;
    }
    for (size_t i = 0; i < brain->nb_layers; i++) {
        total += 4 * brain_pad(brain->layers[i].out_dim);
        total += brain_pad(brain->layers[i].in_dim * brain->layers[i].out_dim);
    }
    ws->arena = brain_arena_alloc(total);
    if (!ws->arena) {
        brain_workspace_free(ws);
        return NULL;
    }
    cursor = ws->arena;
    for (size_t i = 0; i < brain->nb_layers; i++) {
        size_t n = brain_pad(brain->layers[i].out_dim);

        ws->layers[i].z = cursor;
        ws->layers[i].a = cursor + n;
        ws->layers[i].delta = cursor + 2 * n;
        ws->layers[i].db = cursor + 3 * n;
        ws->layers[i].dw = cursor + 4 * n;
        cursor += 4 * n +
            brain_pad(brain->layers[i].in_dim * brain->layers[i].out_dim);
    }
    return ws;
}

void brain_workspace_free(brain_workspace_t *ws)
{
    if (!ws)
        return;
    free(ws->arena);
    free(ws->layers);
    free(ws);
}

void brain_workspace_reset(const brain_t *brain, brain_workspace_t *ws)
{
    for (size_t i = 0; i < brain->nb_layers; i++) {
        memset(ws->layers[i].dw, 0,
            brain->layers[i].in_dim * brain->layers[i].out_dim * sizeof(float));
        memset(ws->layers[i].db, 0, brain->layers[i].out_dim * sizeof(float));
    }
    ws->loss = 0.0;
}
