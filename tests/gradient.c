#include "brain_internal.h"
#include "check.h"
#include <math.h>

static double loss_of(brain_t *brain, brain_workspace_t *ws, const float *in,
    const float *target)
{
    brain_workspace_reset(brain, ws);
    brain_forward(brain, ws, in);
    brain_backward(brain, ws, in, target);
    return ws->loss;
}

static double worst_error(brain_t *brain, const float *in, const float *target)
{
    brain_workspace_t *ws = brain_workspace_create(brain);
    const float eps = 1e-3f;
    double worst = 0.0;
    double plus;
    double minus;
    double num;
    double ana;
    float keep;

    loss_of(brain, ws, in, target);
    for (size_t l = 0; l < brain->nb_layers; l++) {
        brain_layer_t *layer = &brain->layers[l];
        size_t nw = layer->in_dim * layer->out_dim;

        for (size_t k = 0; k < nw + layer->out_dim; k++) {
            float *param = k < nw ? &layer->w[k] : &layer->b[k - nw];
            ana = k < nw ? ws->layers[l].dw[k] : ws->layers[l].db[k - nw];
            keep = *param;
            *param = keep + eps;
            plus = loss_of(brain, ws, in, target);
            *param = keep - eps;
            minus = loss_of(brain, ws, in, target);
            *param = keep;
            num = (plus - minus) / (2.0 * eps);
            worst = fmax(worst, fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-2));
        }
    }
    loss_of(brain, ws, in, target);
    brain_workspace_free(ws);
    return worst;
}

static void check_activation(brain_activation_t act, const char *label)
{
    const float in[] = {0.7f, -0.3f, 0.5f};
    const float target[] = {0.2f, 0.9f};
    brain_layer_spec_t specs[] = {
        {3, BRAIN_ACT_LINEAR}, {5, act}, {4, act}, {2, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 4);

    expect(brain != NULL, label);
    if (!brain)
        return;
    brain_randomize(brain, 42);
    for (size_t l = 0; l < brain->nb_layers; l++)
        for (size_t i = 0; i < brain->layers[l].out_dim; i++)
            brain->layers[l].b[i] = 0.1f * (float)(i + 1);
    expect(worst_error(brain, in, target) < 2e-2, label);
    brain_free(brain);
}

static void check_memory_layout(void)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR}, {4, BRAIN_ACT_RELU}, {1, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 3);

    expect(brain && brain->nb_layers == 2, "two weight layers for {2,4,1}");
    if (!brain)
        return;
    expect(brain->layers[0].in_dim == 2 && brain->layers[0].out_dim == 4,
        "layer 0 is 4x2");
    expect(brain->layers[1].in_dim == 4 && brain->layers[1].out_dim == 1,
        "layer 1 is 1x4");
    expect((uintptr_t)brain->arena % BRAIN_ALIGN == 0, "arena aligned on 64");
    expect((uintptr_t)brain->layers[1].w % BRAIN_ALIGN == 0, "w aligned on 64");
    expect((uintptr_t)brain->layers[1].b % BRAIN_ALIGN == 0, "b aligned on 64");
    brain_free(brain);
}

int main(void)
{
    check_activation(BRAIN_ACT_LINEAR, "gradient linear");
    check_activation(BRAIN_ACT_SIGMOID, "gradient sigmoid");
    check_activation(BRAIN_ACT_RELU, "gradient relu");
    check_activation(BRAIN_ACT_LEAKY_RELU, "gradient leaky relu");
    check_activation(BRAIN_ACT_TANH, "gradient tanh");
    check_memory_layout();
    return finish("gradient");
}
