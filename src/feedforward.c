/*
* Made by saravenpi 2024
* project: brain.h
* file: feedforward.c
*/

#include "brain_internal.h"

static void layer_forward(
    const brain_layer_t *layer, const float *x, brain_buffers_t *buf)
{
    const float *row;
    float sum;

    for (size_t i = 0; i < layer->out_dim; i++) {
        row = layer->w + i * layer->in_dim;
        sum = layer->b[i];
        for (size_t j = 0; j < layer->in_dim; j++)
            sum += row[j] * x[j];
        buf->z[i] = sum;
    }
    brain_act_apply(layer->activation, buf->z, buf->a, layer->out_dim);
}

void brain_forward(
    const brain_t *brain, brain_workspace_t *ws, const float *input)
{
    const float *x = input;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer_forward(&brain->layers[l], x, &ws->layers[l]);
        x = ws->layers[l].a;
    }
}
