/*
* Made by saravenpi 2024
* project: brain.h
* file: backpropagate.c
*/

#include "brain_internal.h"
#include <string.h>

static void output_delta(const brain_t *brain, brain_workspace_t *ws,
    const float *target)
{
    const brain_layer_t *layer = &brain->layers[brain->nb_layers - 1];
    brain_buffers_t *buf = &ws->layers[brain->nb_layers - 1];
    float err;

    for (size_t i = 0; i < layer->out_dim; i++) {
        err = buf->a[i] - target[i];
        buf->delta[i] = err;
        ws->loss += 0.5 * (double)err * (double)err;
    }
    brain_act_grad(
        layer->activation, buf->z, buf->a, buf->delta, layer->out_dim);
}

static void accumulate(const brain_layer_t *layer, brain_buffers_t *buf,
    const float *prev_a)
{
    float *row;
    float d;

    for (size_t i = 0; i < layer->out_dim; i++) {
        d = buf->delta[i];
        row = buf->dw + i * layer->in_dim;
        for (size_t j = 0; j < layer->in_dim; j++)
            row[j] += d * prev_a[j];
        buf->db[i] += d;
    }
}

static void propagate(const brain_layer_t *layer, const brain_buffers_t *buf,
    const brain_layer_t *prev_layer, brain_buffers_t *prev)
{
    const float *row;
    float d;

    memset(prev->delta, 0, layer->in_dim * sizeof(float));
    for (size_t i = 0; i < layer->out_dim; i++) {
        row = layer->w + i * layer->in_dim;
        d = buf->delta[i];
        for (size_t j = 0; j < layer->in_dim; j++)
            prev->delta[j] += row[j] * d;
    }
    brain_act_grad(
        prev_layer->activation, prev->z, prev->a, prev->delta, layer->in_dim);
}

void brain_backward(const brain_t *brain, brain_workspace_t *ws,
    const float *input, const float *target)
{
    const float *prev_a;

    output_delta(brain, ws, target);
    for (size_t l = brain->nb_layers; l-- > 0;) {
        prev_a = l == 0 ? input : ws->layers[l - 1].a;
        accumulate(&brain->layers[l], &ws->layers[l], prev_a);
        if (l > 0)
            propagate(&brain->layers[l], &ws->layers[l], &brain->layers[l - 1],
                &ws->layers[l - 1]);
    }
}
