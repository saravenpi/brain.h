#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

#define NB_ACTS 5
#define NB_SIZES 5
#define MAX_BATCH 65
#define TOL 1e-5

static const brain_activation_t acts[NB_ACTS] = {
    BRAIN_ACT_LINEAR, BRAIN_ACT_SIGMOID, BRAIN_ACT_RELU, BRAIN_ACT_LEAKY_RELU,
    BRAIN_ACT_TANH};
static const size_t sizes[NB_SIZES] = {1, 3, 7, 17, 33};
static const size_t batches[] = {1, 2, 5, 32, 33, 65};

static float inputs[MAX_BATCH * 33];
static float targets[MAX_BATCH * 33];

typedef struct {
    double *z, *a, *d, *dw, *db;
} ref_layer_t;

typedef struct {
    ref_layer_t *layers;
    double *x;
    double loss;
    size_t nl;
} ref_t;

static float rnd(uint32_t *s)
{
    *s = *s * 1664525u + 1013904223u;
    return (float)(*s >> 8) / 8388608.0f - 1.0f;
}

static void fill(float *v, size_t n, uint32_t seed)
{
    for (size_t i = 0; i < n; i++)
        v[i] = rnd(&seed);
}

static brain_t *make_net(size_t s, brain_activation_t act, uint32_t seed)
{
    brain_layer_spec_t specs[] = {
        {s, BRAIN_ACT_LINEAR}, {s + 2, act}, {s, act}};
    brain_t *brain = brain_create(specs, 3);

    if (!brain)
        return NULL;
    brain_randomize(brain, seed);
    for (size_t l = 0; l < brain->nb_layers; l++)
        for (size_t o = 0; o < brain->layers[l].out_dim; o++)
            brain->layers[l].b[o] = 0.5f * rnd(&seed);
    return brain;
}

static double ref_act(brain_activation_t act, double z)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        return 1.0 / (1.0 + exp(-z));
    case BRAIN_ACT_RELU:
        return z > 0.0 ? z : 0.0;
    case BRAIN_ACT_LEAKY_RELU:
        return z > 0.0 ? z : 0.01 * z;
    case BRAIN_ACT_TANH:
        return tanh(z);
    default:
        return z;
    }
}

static double ref_dact(brain_activation_t act, double z, double a)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        return a * (1.0 - a);
    case BRAIN_ACT_RELU:
        return z > 0.0 ? 1.0 : 0.0;
    case BRAIN_ACT_LEAKY_RELU:
        return z > 0.0 ? 1.0 : 0.01;
    case BRAIN_ACT_TANH:
        return 1.0 - a * a;
    default:
        return 1.0;
    }
}

static ref_t *ref_new(const brain_t *brain)
{
    ref_t *r = calloc(1, sizeof(*r));
    ref_layer_t *rl;
    size_t in;
    size_t out;

    r->nl = brain->nb_layers;
    r->layers = calloc(r->nl, sizeof(*r->layers));
    r->x = calloc(brain->input_dim, sizeof(double));
    for (size_t l = 0; l < r->nl; l++) {
        in = brain->layers[l].in_dim;
        out = brain->layers[l].out_dim;
        rl = &r->layers[l];
        rl->z = calloc(out, sizeof(double));
        rl->a = calloc(out, sizeof(double));
        rl->d = calloc(out, sizeof(double));
        rl->db = calloc(out, sizeof(double));
        rl->dw = calloc(in * out, sizeof(double));
    }
    return r;
}

static void ref_free(ref_t *r)
{
    for (size_t l = 0; l < r->nl; l++) {
        free(r->layers[l].z);
        free(r->layers[l].a);
        free(r->layers[l].d);
        free(r->layers[l].db);
        free(r->layers[l].dw);
    }
    free(r->layers);
    free(r->x);
    free(r);
}

static void ref_sample(const brain_t *brain, ref_t *r, const float *in,
    const float *target)
{
    const brain_layer_t *layer;
    ref_layer_t *rl;
    const double *prev;
    double s;
    double err;

    for (size_t k = 0; k < brain->input_dim; k++)
        r->x[k] = in[k];
    prev = r->x;
    for (size_t l = 0; l < r->nl; l++) {
        layer = &brain->layers[l];
        rl = &r->layers[l];
        for (size_t o = 0; o < layer->out_dim; o++) {
            s = layer->b[o];
            for (size_t k = 0; k < layer->in_dim; k++)
                s += (double)layer->w[o * layer->in_dim + k] * prev[k];
            rl->z[o] = s;
            rl->a[o] = ref_act(layer->activation, s);
        }
        prev = rl->a;
    }
    layer = &brain->layers[r->nl - 1];
    rl = &r->layers[r->nl - 1];
    for (size_t o = 0; o < layer->out_dim; o++) {
        err = rl->a[o] - target[o];
        r->loss += 0.5 * err * err;
        rl->d[o] = err * ref_dact(layer->activation, rl->z[o], rl->a[o]);
    }
    for (size_t l = r->nl; l-- > 0;) {
        layer = &brain->layers[l];
        rl = &r->layers[l];
        prev = l == 0 ? r->x : r->layers[l - 1].a;
        for (size_t o = 0; o < layer->out_dim; o++) {
            rl->db[o] += rl->d[o];
            for (size_t k = 0; k < layer->in_dim; k++)
                rl->dw[o * layer->in_dim + k] += rl->d[o] * prev[k];
        }
        if (l == 0)
            continue;
        for (size_t k = 0; k < layer->in_dim; k++) {
            s = 0.0;
            for (size_t o = 0; o < layer->out_dim; o++)
                s += rl->d[o] * layer->w[o * layer->in_dim + k];
            r->layers[l - 1].d[k] = s * ref_dact(brain->layers[l - 1].activation,
                r->layers[l - 1].z[k], r->layers[l - 1].a[k]);
        }
    }
}

static ref_t *ref_run(const brain_t *brain, size_t count)
{
    ref_t *r = ref_new(brain);

    for (size_t i = 0; i < count; i++)
        ref_sample(brain, r, inputs + i * brain->input_dim,
            targets + i * brain->output_dim);
    return r;
}

static int close_to(double got, double want)
{
    return fabs(got - want) <= TOL * (1.0 + fabs(want));
}

static void check_batch(size_t s, brain_activation_t act, size_t count)
{
    brain_t *brain = make_net(s, act, 5);
    brain_dataset_t data = {inputs, targets, MAX_BATCH, s, s};
    brain_workspace_t *ws = brain_workspace_create_rows(brain, BRAIN_CHUNK);
    size_t order[MAX_BATCH];
    brain_job_t job;
    ref_t *r;

    for (size_t i = 0; i < count; i++)
        order[i] = i;
    job = (brain_job_t){brain, &data, order, ws, count};
    brain_grads_clear(brain, ws);
    brain_job_run(&job);
    r = ref_run(brain, count);
    CHECK(close_to(ws->loss, r->loss));
    for (size_t l = 0; l < brain->nb_layers; l++) {
        for (size_t k = 0; k < brain->layers[l].in_dim * brain->layers[l].out_dim; k++)
            CHECK(close_to(ws->layers[l].dw[k], r->layers[l].dw[k]));
        for (size_t o = 0; o < brain->layers[l].out_dim; o++)
            CHECK(close_to(ws->layers[l].db[o], r->layers[l].db[o]));
    }
    ref_free(r);
    brain_workspace_free(ws);
    brain_free(brain);
}

static void check_train(size_t s, brain_activation_t act, int threads)
{
    size_t n = MAX_BATCH;
    brain_dataset_t data = {inputs, targets, n, s, s};
    brain_t *net = make_net(s, act, 11);
    brain_t *base = make_net(s, act, 11);
    brain_train_cfg_t cfg = {
        .epochs = 1,
        .batch_size = n,
        .learning_rate = 1.0f,
        .max_threads = threads,
    };
    float final_loss = 0.0f;
    ref_t *r = ref_run(base, n);
    double want;

    CHECK(brain_train(net, &data, &cfg, &final_loss) == 0);
    CHECK(fabs((double)final_loss - r->loss / (double)n) <=
        1e-5 * (1.0 + r->loss / (double)n));
    for (size_t l = 0; l < net->nb_layers; l++) {
        size_t nw = net->layers[l].in_dim * net->layers[l].out_dim;

        for (size_t k = 0; k < nw; k++) {
            want = (double)base->layers[l].w[k] - r->layers[l].dw[k] / (double)n;
            CHECK(close_to((double)net->layers[l].w[k], want));
        }
        for (size_t o = 0; o < net->layers[l].out_dim; o++) {
            want = (double)base->layers[l].b[o] - r->layers[l].db[o] / (double)n;
            CHECK(close_to((double)net->layers[l].b[o], want));
        }
    }
    if (s == 33 && threads == 3)
        CHECK(brain_threads_for(net, n, threads) == 3);
    ref_free(r);
    brain_free(net);
    brain_free(base);
}

int main(void)
{
    for (size_t a = 0; a < NB_ACTS; a++)
        for (size_t si = 0; si < NB_SIZES; si++) {
            fill(inputs, sizeof inputs / sizeof inputs[0], 7 + (uint32_t)si);
            fill(targets, sizeof targets / sizeof targets[0], 99 + (uint32_t)si);
            for (size_t bi = 0; bi < sizeof batches / sizeof batches[0]; bi++)
                check_batch(sizes[si], acts[a], batches[bi]);
        }
    for (size_t a = 0; a < NB_ACTS; a++)
        for (size_t si = 0; si < NB_SIZES; si++) {
            fill(inputs, sizeof inputs / sizeof inputs[0], 7 + (uint32_t)si);
            fill(targets, sizeof targets / sizeof targets[0], 99 + (uint32_t)si);
            check_train(sizes[si], acts[a], 1);
            check_train(sizes[si], acts[a], 3);
        }
    return finish("batched");
}
