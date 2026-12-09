#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

static brain_workspace_t *backprop(brain_t *brain, const float *in,
    const float *target)
{
    brain_workspace_t *ws = brain_workspace_create_rows(brain, 1);

    brain_forward(brain, ws, in);
    brain_backward(brain, ws, in, target);
    return ws;
}

static double loss_of(brain_t *brain, const float *in, const float *target)
{
    brain_workspace_t *ws = backprop(brain, in, target);
    double loss = ws->loss;

    brain_workspace_free(ws);
    return loss;
}

static double worst_error(brain_t *brain, const float *in, const float *target)
{
    brain_workspace_t *ws = backprop(brain, in, target);
    const float eps = 1e-3f;
    double worst = 0.0;
    double plus;
    double minus;
    double num;
    double ana;
    float keep;

    for (size_t l = 0; l < brain->nb_layers; l++) {
        brain_layer_t *layer = &brain->layers[l];
        size_t nw = layer->in_dim * layer->out_dim;

        for (size_t k = 0; k < nw + layer->out_dim; k++) {
            float *param = k < nw ? &layer->w[k] : &layer->b[k - nw];
            ana = k < nw ? ws->layers[l].dw[k] : ws->layers[l].db[k - nw];
            keep = *param;
            *param = keep + eps;
            plus = loss_of(brain, in, target);
            *param = keep - eps;
            minus = loss_of(brain, in, target);
            *param = keep;
            num = (plus - minus) / (2.0 * eps);
            worst = fmax(worst, fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-2));
        }
    }
    brain_workspace_free(ws);
    return worst;
}

static double gradient_error(brain_activation_t act)
{
    const float in[] = {0.7f, -0.3f, 0.5f};
    const float target[] = {0.2f, 0.9f};
    brain_layer_spec_t specs[] = {
        {3, BRAIN_ACT_LINEAR}, {5, act}, {4, act}, {2, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 4);
    double err = 1.0;

    if (!brain)
        return err;
    brain_randomize(brain, 42);
    for (size_t l = 0; l < brain->nb_layers; l++)
        for (size_t i = 0; i < brain->layers[l].out_dim; i++)
            brain->layers[l].b[i] = 0.1f * (float)(i + 1);
    err = worst_error(brain, in, target);
    brain_free(brain);
    return err;
}

static void test_gradient_linear(void)
{
    CHECK(gradient_error(BRAIN_ACT_LINEAR) < 2e-2);
}

static void test_gradient_sigmoid(void)
{
    CHECK(gradient_error(BRAIN_ACT_SIGMOID) < 2e-2);
}

static void test_gradient_relu(void)
{
    CHECK(gradient_error(BRAIN_ACT_RELU) < 2e-2);
}

static void test_gradient_leaky_relu(void)
{
    CHECK(gradient_error(BRAIN_ACT_LEAKY_RELU) < 2e-2);
}

static void test_gradient_tanh(void)
{
    CHECK(gradient_error(BRAIN_ACT_TANH) < 2e-2);
}

int main(void)
{
    test_gradient_linear();
    test_gradient_sigmoid();
    test_gradient_relu();
    test_gradient_leaky_relu();
    test_gradient_tanh();
    return finish("gradient");
}
