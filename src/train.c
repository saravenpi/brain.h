/*
* Made by saravenpi 2024
* project: brain.h
* file: train.c
*/

#include "brain_internal.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    const brain_t *brain;
    const brain_dataset_t *data;
    const size_t *order;
    brain_workspace_t *ws;
    size_t count;
} job_t;

typedef struct {
    brain_t *brain;
    const brain_dataset_t *data;
    size_t *order;
    int nt;
    brain_workspace_t **ws;
    job_t *jobs;
    pthread_t *threads;
    int *spawned;
} trainer_t;

static void *job_run(void *arg)
{
    job_t *job = arg;
    const brain_dataset_t *data = job->data;
    const float *input;
    size_t idx;

    brain_workspace_reset(job->brain, job->ws);
    for (size_t k = 0; k < job->count; k++) {
        idx = job->order[k];
        input = data->inputs + idx * data->input_dim;
        brain_forward(job->brain, job->ws, input);
        brain_backward(job->brain, job->ws, input,
            data->targets + idx * data->output_dim);
    }
    return NULL;
}

static void trainer_free(trainer_t *t)
{
    if (t->ws)
        for (int i = 0; i < t->nt; i++)
            brain_workspace_free(t->ws[i]);
    free(t->ws);
    free(t->jobs);
    free(t->threads);
    free(t->spawned);
    free(t->order);
}

static int trainer_init(
    trainer_t *t, brain_t *brain, const brain_dataset_t *data, int nt)
{
    t->brain = brain;
    t->data = data;
    t->nt = nt;
    t->order = malloc(data->nb_samples * sizeof(size_t));
    t->ws = calloc((size_t)nt, sizeof(*t->ws));
    t->jobs = calloc((size_t)nt, sizeof(*t->jobs));
    t->threads = calloc((size_t)nt, sizeof(*t->threads));
    t->spawned = calloc((size_t)nt, sizeof(*t->spawned));
    if (!t->order || !t->ws || !t->jobs || !t->threads || !t->spawned)
        return -1;
    for (int i = 0; i < nt; i++) {
        t->ws[i] = brain_workspace_create(brain);
        if (!t->ws[i])
            return -1;
    }
    for (size_t k = 0; k < data->nb_samples; k++)
        t->order[k] = k;
    return 0;
}

static void shuffle(size_t *order, size_t n, uint32_t *rng)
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

static int split_batch(trainer_t *t, size_t start, size_t len)
{
    size_t used = (size_t)t->nt < len ? (size_t)t->nt : len;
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

static void run_jobs(trainer_t *t, int used)
{
    for (int i = 1; i < used; i++)
        t->spawned[i] =
            pthread_create(&t->threads[i], NULL, job_run, &t->jobs[i]) == 0;
    job_run(&t->jobs[0]);
    for (int i = 1; i < used; i++) {
        if (t->spawned[i])
            pthread_join(t->threads[i], NULL);
        else
            job_run(&t->jobs[i]);
    }
}

static void add_grads(
    const brain_layer_t *layer, brain_buffers_t *dst, const brain_buffers_t *src)
{
    for (size_t k = 0; k < layer->in_dim * layer->out_dim; k++)
        dst->dw[k] += src->dw[k];
    for (size_t k = 0; k < layer->out_dim; k++)
        dst->db[k] += src->db[k];
}

static void sgd_step(
    brain_layer_t *layer, const brain_buffers_t *grads, float scale)
{
    for (size_t k = 0; k < layer->in_dim * layer->out_dim; k++)
        layer->w[k] -= scale * grads->dw[k];
    for (size_t k = 0; k < layer->out_dim; k++)
        layer->b[k] -= scale * grads->db[k];
}

static double finish_batch(trainer_t *t, int used, float scale)
{
    double loss = t->ws[0]->loss;

    for (int i = 1; i < used; i++) {
        loss += t->ws[i]->loss;
        for (size_t l = 0; l < t->brain->nb_layers; l++)
            add_grads(&t->brain->layers[l], &t->ws[0]->layers[l],
                &t->ws[i]->layers[l]);
    }
    for (size_t l = 0; l < t->brain->nb_layers; l++)
        sgd_step(&t->brain->layers[l], &t->ws[0]->layers[l], scale);
    return loss;
}

static float run_epochs(
    trainer_t *t, const brain_train_cfg_t *cfg, size_t batch, FILE *log)
{
    size_t n = t->data->nb_samples;
    uint32_t rng = 0x2545F491u;
    double loss;
    double last = 0.0;
    size_t len;
    int used;

    for (size_t epoch = 1; epoch <= cfg->epochs; epoch++) {
        shuffle(t->order, n, &rng);
        loss = 0.0;
        for (size_t start = 0; start < n; start += batch) {
            len = n - start < batch ? n - start : batch;
            used = split_batch(t, start, len);
            run_jobs(t, used);
            loss += finish_batch(t, used, cfg->learning_rate / (float)len);
        }
        last = loss / (double)n;
        if (log)
            fprintf(log, "%zu %f\n", epoch, last);
    }
    return (float)last;
}

static int args_valid(const brain_t *brain, const brain_dataset_t *data,
    const brain_train_cfg_t *cfg)
{
    if (!brain || !data || !cfg || !data->inputs || !data->targets)
        return 0;
    return data->nb_samples > 0 && data->input_dim == brain->input_dim &&
        data->output_dim == brain->output_dim;
}

int brain_train(brain_t *brain, const brain_dataset_t *dataset,
    const brain_train_cfg_t *cfg, float *final_loss)
{
    trainer_t t = {0};
    FILE *log = NULL;
    size_t batch;
    int nt = cfg && cfg->max_threads > 1 ? cfg->max_threads : 1;
    float loss = 0.0f;
    int status;

    if (!args_valid(brain, dataset, cfg))
        return -1;
    batch = cfg->batch_size;
    if (batch == 0 || batch > dataset->nb_samples)
        batch = dataset->nb_samples;
    if ((size_t)nt > batch)
        nt = (int)batch;
    if (cfg->log_path && !(log = fopen(cfg->log_path, "a")))
        return -1;
    status = trainer_init(&t, brain, dataset, nt);
    if (status == 0)
        loss = run_epochs(&t, cfg, batch, log);
    trainer_free(&t);
    if (log)
        fclose(log);
    if (status == 0 && final_loss)
        *final_loss = loss;
    return status;
}
