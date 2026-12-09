/*
* Made by saravenpi 2024
* project: brain.h
* file: file.c
*/

#include "brain_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FILE_VERSION 1u

static const char MAGIC[4] = {'B', 'R', 'A', 'I'};

static int write_u32(FILE *f, uint32_t v)
{
    unsigned char b[4] = {
        (unsigned char)v,
        (unsigned char)(v >> 8),
        (unsigned char)(v >> 16),
        (unsigned char)(v >> 24),
    };

    return fwrite(b, 1, 4, f) == 4 ? 0 : -1;
}

static int read_u32(FILE *f, uint32_t *v)
{
    unsigned char b[4];

    if (fread(b, 1, 4, f) != 4)
        return -1;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
        (uint32_t)b[3] << 24;
    return 0;
}

static int write_header(const brain_t *brain, FILE *f)
{
    if (fwrite(MAGIC, 1, 4, f) != 4)
        return -1;
    if (write_u32(f, FILE_VERSION) || write_u32(f, (uint32_t)brain->nb_layers + 1))
        return -1;
    if (write_u32(f, (uint32_t)brain->input_dim) || write_u32(f, 0))
        return -1;
    for (size_t l = 0; l < brain->nb_layers; l++)
        if (write_u32(f, (uint32_t)brain->layers[l].out_dim) ||
            write_u32(f, (uint32_t)brain->layers[l].activation))
            return -1;
    return 0;
}

static int write_params(const brain_t *brain, FILE *f)
{
    const brain_layer_t *layer;
    size_t nw;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer = &brain->layers[l];
        nw = layer->in_dim * layer->out_dim;
        if (fwrite(layer->w, sizeof(float), nw, f) != nw ||
            fwrite(layer->b, sizeof(float), layer->out_dim, f) != layer->out_dim)
            return -1;
    }
    return 0;
}

int brain_save(const brain_t *brain, const char *path)
{
    FILE *f;
    int status;

    if (!brain || !path)
        return -1;
    f = fopen(path, "wb");
    if (!f)
        return -1;
    status = write_header(brain, f) == 0 && write_params(brain, f) == 0 ? 0 : -1;
    if (fclose(f) != 0)
        status = -1;
    return status;
}

static int read_specs(FILE *f, brain_layer_spec_t **specs, size_t *nb_specs)
{
    char magic[4];
    uint32_t version;
    uint32_t count;
    uint32_t size;
    uint32_t act;

    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, MAGIC, 4) != 0)
        return -1;
    if (read_u32(f, &version) || version != FILE_VERSION || read_u32(f, &count))
        return -1;
    if (count < 2 || count > BRAIN_MAX_LAYERS)
        return -1;
    *specs = calloc(count, sizeof(**specs));
    if (!*specs)
        return -1;
    for (uint32_t i = 0; i < count; i++) {
        if (read_u32(f, &size) || read_u32(f, &act) ||
            act > (uint32_t)BRAIN_ACT_TANH) {
            free(*specs);
            *specs = NULL;
            return -1;
        }
        (*specs)[i].size = size;
        (*specs)[i].activation = (brain_activation_t)act;
    }
    *nb_specs = count;
    return 0;
}

static int read_params(brain_t *brain, FILE *f)
{
    const brain_layer_t *layer;
    size_t nw;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        layer = &brain->layers[l];
        nw = layer->in_dim * layer->out_dim;
        if (fread(layer->w, sizeof(float), nw, f) != nw ||
            fread(layer->b, sizeof(float), layer->out_dim, f) != layer->out_dim)
            return -1;
    }
    return 0;
}

brain_t *brain_load(const char *path)
{
    brain_layer_spec_t *specs = NULL;
    brain_t *brain = NULL;
    size_t nb_specs = 0;
    FILE *f;

    if (!path || !(f = fopen(path, "rb")))
        return NULL;
    if (read_specs(f, &specs, &nb_specs) == 0) {
        brain = brain_create(specs, nb_specs);
        free(specs);
    }
    if (brain && read_params(brain, f) != 0) {
        brain_free(brain);
        brain = NULL;
    }
    fclose(f);
    return brain;
}
