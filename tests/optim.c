#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>

static const float XOR_IN[] = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
static const float XOR_OUT[] = {0.0f, 1.0f, 1.0f, 0.0f};
static const brain_dataset_t XOR = {XOR_IN, XOR_OUT, 4, 2, 1};

#define CLS_N 300
#define CLS_TEST 600
static float cls_train_x[CLS_N * 2];
static float cls_train_y[CLS_N * 3];
static float cls_test_x[CLS_TEST * 2];
static float cls_test_y[CLS_TEST * 3];
static uint32_t cls_state = 12345u;

static float cls_rand(void)
{
    cls_state = cls_state * 1664525u + 1013904223u;
    return (float)(cls_state >> 8) / 16777216.0f;
}

static void cls_make(float *x, float *y, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        size_t c = i % 3;
        float ang = 2.0f * (float)M_PI * (float)c / 3.0f;
        float r = 1.0f + 0.9f * (cls_rand() - 0.5f);
        float a = ang + 1.4f * (cls_rand() - 0.5f);

        x[i * 2] = r * cosf(a);
        x[i * 2 + 1] = r * sinf(a);
        for (size_t k = 0; k < 3; k++)
            y[i * 3 + k] = k == c ? 1.0f : 0.0f;
    }
}

static brain_t *make_xor(brain_activation_t hidden, uint32_t seed)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR}, {4, hidden}, {1, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 3);

    brain_randomize(brain, seed);
    return brain;
}

static float train_xor(brain_optimizer_t opt, float lr, float momentum,
    size_t epochs, uint32_t seed)
{
    brain_t *brain = make_xor(BRAIN_ACT_TANH, seed);
    brain_train_cfg_t cfg = {
        .epochs = epochs,
        .batch_size = 4,
        .learning_rate = lr,
        .max_threads = 1,
        .optimizer = opt,
        .momentum = momentum,
    };
    float loss = -1.0f;

    CHECK(brain_train(brain, &XOR, &cfg, &loss) == 0);
    brain_free(brain);
    return loss;
}

static void test_sgd_matches_baseline(void)
{
    brain_t *brain = make_xor(BRAIN_ACT_SIGMOID, 7);
    brain_train_cfg_t cfg = {
        .epochs = 3000,
        .batch_size = 4,
        .learning_rate = 0.5f,
        .max_threads = 1,
    };
    float loss = -1.0f;

    CHECK(brain_train(brain, &XOR, &cfg, &loss) == 0);
    CHECK(fabsf(loss - 0.00748508656f) < 1e-7f);
    brain_free(brain);
}

static void test_softmax_normalised_and_stable(void)
{
    const float huge[] = {1000.0f, 1001.0f, 999.0f};
    const float flat[] = {0.1f, 0.2f, 0.3f};
    const float extreme[] = {-1e30f, 0.0f, 1e30f};
    float a[3];

    brain_act_apply(BRAIN_ACT_SOFTMAX, huge, a, 3);
    CHECK(fabsf(a[0] + a[1] + a[2] - 1.0f) < 1e-6f);
    CHECK(a[1] > a[0] && a[0] > a[2]);
    brain_act_apply(BRAIN_ACT_SOFTMAX, extreme, a, 3);
    CHECK(a[0] == 0.0f && a[1] == 0.0f && a[2] == 1.0f);
    brain_act_apply(BRAIN_ACT_SOFTMAX, flat, a, 3);
    CHECK(fabsf(a[0] + a[1] + a[2] - 1.0f) < 1e-6f);
}

static void test_softmax_only_on_last_layer(void)
{
    brain_layer_spec_t bad[] = {
        {2, BRAIN_ACT_LINEAR}, {3, BRAIN_ACT_SOFTMAX}, {2, BRAIN_ACT_LINEAR}};
    brain_layer_spec_t good[] = {
        {2, BRAIN_ACT_LINEAR}, {3, BRAIN_ACT_TANH}, {2, BRAIN_ACT_SOFTMAX}};
    brain_t *brain;

    CHECK(brain_create(bad, 3) == NULL);
    brain = brain_create(good, 3);
    CHECK(brain != NULL);
    brain_free(brain);
}

static double loss_of(brain_t *brain, brain_loss_t loss, const float *in,
    const float *target)
{
    brain_workspace_t *ws = brain_workspace_create_rows(brain, 1);
    double value;

    ws->loss_kind = loss;
    brain_forward(brain, ws, in);
    brain_backward(brain, ws, in, target);
    value = ws->loss;
    brain_workspace_free(ws);
    return value;
}

static double softmax_gradient_error(brain_loss_t loss, const float *target)
{
    const float in[] = {0.7f, -0.3f, 0.5f};
    brain_layer_spec_t specs[] = {
        {3, BRAIN_ACT_LINEAR}, {4, BRAIN_ACT_TANH}, {3, BRAIN_ACT_SOFTMAX}};
    brain_t *brain = brain_create(specs, 3);
    brain_workspace_t *ws;
    const float eps = 1e-3f;
    double worst = 0.0;
    double plus;
    double minus;
    double num;
    double ana;
    float keep;

    brain_randomize(brain, 42);
    ws = brain_workspace_create_rows(brain, 1);
    ws->loss_kind = loss;
    brain_forward(brain, ws, in);
    brain_backward(brain, ws, in, target);
    for (size_t l = 0; l < brain->nb_layers; l++) {
        brain_layer_t *layer = &brain->layers[l];
        size_t nw = layer->in_dim * layer->out_dim;

        for (size_t k = 0; k < nw + layer->out_dim; k++) {
            float *param = k < nw ? &layer->w[k] : &layer->b[k - nw];

            ana = k < nw ? ws->layers[l].dw[k] : ws->layers[l].db[k - nw];
            keep = *param;
            *param = keep + eps;
            plus = loss_of(brain, loss, in, target);
            *param = keep - eps;
            minus = loss_of(brain, loss, in, target);
            *param = keep;
            num = (plus - minus) / (2.0 * eps);
            worst = fmax(worst,
                fabs(num - ana) / (fabs(num) + fabs(ana) + 1e-2));
        }
    }
    brain_workspace_free(ws);
    brain_free(brain);
    return worst;
}

static void test_softmax_gradients(void)
{
    const float ce_target[] = {0.0f, 1.0f, 0.0f};
    const float mse_target[] = {0.2f, 0.5f, 0.3f};

    CHECK(softmax_gradient_error(BRAIN_LOSS_CROSS_ENTROPY, ce_target) < 2e-2);
    CHECK(softmax_gradient_error(BRAIN_LOSS_MSE, mse_target) < 2e-2);
}

static void test_momentum_and_adam_beat_sgd(void)
{
    for (uint32_t seed = 1; seed <= 3; seed++) {
        float sgd = train_xor(BRAIN_OPT_SGD, 0.5f, 0.0f, 200, seed);
        float momentum = train_xor(BRAIN_OPT_MOMENTUM, 0.1f, 0.9f, 200, seed);
        float adam = train_xor(BRAIN_OPT_ADAM, 0.01f, 0.0f, 200, seed);

        CHECK(momentum < sgd);
        CHECK(adam < sgd);
    }
}

static void test_adam_first_step_is_lr(void)
{
    const float in[] = {0.5f, -0.25f};
    const float target[] = {1.0f};
    brain_dataset_t data = {in, target, 1, 2, 1};
    brain_layer_spec_t specs[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    brain_train_cfg_t cfg = {
        .epochs = 1,
        .batch_size = 1,
        .learning_rate = 0.01f,
        .max_threads = 1,
        .optimizer = BRAIN_OPT_ADAM,
    };
    float w0[2];
    float b0;

    brain_randomize(brain, 11);
    w0[0] = brain->layers[0].w[0];
    w0[1] = brain->layers[0].w[1];
    b0 = brain->layers[0].b[0];
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    CHECK(fabsf(fabsf(brain->layers[0].w[0] - w0[0]) - 0.01f) < 1e-6f);
    CHECK(fabsf(fabsf(brain->layers[0].w[1] - w0[1]) - 0.01f) < 1e-6f);
    CHECK(fabsf(fabsf(brain->layers[0].b[0] - b0) - 0.01f) < 1e-6f);
    brain_free(brain);
}

static void test_weight_decay_shrinks_weights_not_biases(void)
{
    const float in[] = {0.0f, 0.0f};
    const float target[] = {0.5f};
    brain_dataset_t data = {in, target, 1, 2, 1};
    brain_layer_spec_t specs[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    brain_train_cfg_t cfg = {
        .epochs = 1,
        .batch_size = 1,
        .learning_rate = 0.1f,
        .max_threads = 1,
        .weight_decay = 2.0f,
    };
    float w0[2];

    brain_randomize(brain, 5);
    brain->layers[0].b[0] = 0.3f;
    w0[0] = brain->layers[0].w[0];
    w0[1] = brain->layers[0].w[1];
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    CHECK(fabsf(brain->layers[0].w[0] - 0.8f * w0[0]) < 1e-6f);
    CHECK(fabsf(brain->layers[0].w[1] - 0.8f * w0[1]) < 1e-6f);
    CHECK(fabsf(brain->layers[0].b[0] - 0.32f) < 1e-6f);
    brain_free(brain);
}

static void test_lr_decay_schedule(void)
{
    brain_train_cfg_t cfg = {.learning_rate = 0.1f};

    CHECK(fabsf(brain_lr_at(&cfg, 1) - 0.1f) < 1e-7f);
    cfg.lr_decay = 0.5f;
    CHECK(fabsf(brain_lr_at(&cfg, 1) - 0.1f) < 1e-7f);
    CHECK(fabsf(brain_lr_at(&cfg, 2) - 0.05f) < 1e-7f);
    CHECK(fabsf(brain_lr_at(&cfg, 3) - 0.025f) < 1e-7f);
    cfg.lr_decay = 1.0f;
    CHECK(brain_lr_at(&cfg, 4) == 0.1f);
    cfg.lr_decay = 0.0f;
    CHECK(brain_lr_at(&cfg, 4) == 0.1f);
}

static double clipped_step(float clip)
{
    const float in[] = {3.0f, -4.0f};
    const float target[] = {10.0f};
    brain_dataset_t data = {in, target, 1, 2, 1};
    brain_layer_spec_t specs[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    brain_train_cfg_t cfg = {
        .epochs = 1,
        .batch_size = 1,
        .learning_rate = 1.0f,
        .max_threads = 1,
        .clip_norm = clip,
    };
    double norm;

    brain_randomize(brain, 1);
    brain->layers[0].w[0] = 0.0f;
    brain->layers[0].w[1] = 0.0f;
    brain->layers[0].b[0] = 0.0f;
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    norm = sqrt((double)brain->layers[0].w[0] * brain->layers[0].w[0] +
        (double)brain->layers[0].w[1] * brain->layers[0].w[1] +
        (double)brain->layers[0].b[0] * brain->layers[0].b[0]);
    brain_free(brain);
    return norm;
}

static void test_clip_norm_bounds_update(void)
{
    CHECK(fabs(clipped_step(1.0f) - 1.0) < 1e-5);
    CHECK(clipped_step(0.0f) > 50.0);
}

static void test_cross_entropy_needs_softmax_or_sigmoid(void)
{
    const float in[] = {0.5f, 0.25f};
    const float target[] = {1.0f};
    brain_dataset_t data = {in, target, 1, 2, 1};
    brain_layer_spec_t linear[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_layer_spec_t sigmoid[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_SIGMOID}};
    brain_layer_spec_t softmax[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_SOFTMAX}};
    brain_train_cfg_t cfg = {
        .epochs = 1,
        .batch_size = 1,
        .learning_rate = 0.1f,
        .max_threads = 1,
        .loss = BRAIN_LOSS_CROSS_ENTROPY,
    };
    brain_t *brain = brain_create(linear, 2);

    CHECK(brain_train(brain, &data, &cfg, NULL) == -1);
    brain_free(brain);
    brain = brain_create(sigmoid, 2);
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    brain_free(brain);
    brain = brain_create(softmax, 2);
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    brain_free(brain);
}

static void test_invalid_optimizer_fields_rejected(void)
{
    brain_layer_spec_t specs[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_SIGMOID}};
    brain_t *brain = brain_create(specs, 2);
    brain_train_cfg_t cfg = {.epochs = 1, .batch_size = 4, .learning_rate = 0.1f};

    cfg.momentum = 1.0f;
    CHECK(brain_train(brain, &XOR, &cfg, NULL) == -1);
    cfg.momentum = 0.0f;
    cfg.beta2 = -0.1f;
    CHECK(brain_train(brain, &XOR, &cfg, NULL) == -1);
    cfg.beta2 = 0.0f;
    cfg.weight_decay = -1.0f;
    CHECK(brain_train(brain, &XOR, &cfg, NULL) == -1);
    cfg.weight_decay = 0.0f;
    cfg.lr_decay = 1.5f;
    CHECK(brain_train(brain, &XOR, &cfg, NULL) == -1);
    cfg.lr_decay = 0.0f;
    cfg.clip_norm = INFINITY;
    CHECK(brain_train(brain, &XOR, &cfg, NULL) == -1);
    brain_free(brain);
}

static void test_divergence_guard_stops_training(void)
{
    brain_layer_spec_t specs[] = {{2, BRAIN_ACT_LINEAR}, {1, BRAIN_ACT_LINEAR}};
    brain_t *brain = brain_create(specs, 2);
    brain_train_cfg_t cfg = {
        .epochs = 1000,
        .batch_size = 1,
        .learning_rate = 1000.0f,
        .max_threads = 1,
    };
    float loss = 0.0f;

    brain_randomize(brain, 3);
    CHECK(brain_train(brain, &XOR, &cfg, &loss) == -1);
    brain_free(brain);
}

static double class_test_ce(brain_t *brain)
{
    float o[3] = {0};
    double sum = 0.0;
    double total;

    for (size_t i = 0; i < CLS_TEST; i++) {
        brain_predict(brain, cls_test_x + i * 2, o);
        total = (double)o[0] + o[1] + o[2];
        for (size_t k = 0; k < 3; k++)
            if (cls_test_y[i * 3 + k] == 1.0f)
                sum -= log(fmax((double)o[k] / total, 1e-7));
    }
    return sum / CLS_TEST;
}

static double class_run(
    brain_activation_t out, brain_loss_t loss, brain_optimizer_t opt, float lr)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR}, {16, BRAIN_ACT_TANH}, {3, out}};
    brain_t *brain = brain_create(specs, 3);
    brain_dataset_t data = {cls_train_x, cls_train_y, CLS_N, 2, 3};
    brain_train_cfg_t cfg = {
        .epochs = 100,
        .batch_size = 32,
        .learning_rate = lr,
        .max_threads = 1,
        .loss = loss,
        .optimizer = opt,
    };
    double ce;

    brain_randomize(brain, 99);
    CHECK(brain_train(brain, &data, &cfg, NULL) == 0);
    ce = class_test_ce(brain);
    brain_free(brain);
    return ce;
}

static void test_softmax_ce_adam_beats_sigmoid_mse_sgd(void)
{
    double softmax_ce;
    double sigmoid_ce;

    cls_make(cls_train_x, cls_train_y, CLS_N);
    cls_make(cls_test_x, cls_test_y, CLS_TEST);
    softmax_ce = class_run(BRAIN_ACT_SOFTMAX, BRAIN_LOSS_CROSS_ENTROPY,
        BRAIN_OPT_ADAM, 0.01f);
    sigmoid_ce = class_run(BRAIN_ACT_SIGMOID, BRAIN_LOSS_MSE, BRAIN_OPT_SGD,
        0.5f);
    CHECK(softmax_ce < sigmoid_ce);
}

int main(void)
{
    test_sgd_matches_baseline();
    test_softmax_normalised_and_stable();
    test_softmax_only_on_last_layer();
    test_softmax_gradients();
    test_momentum_and_adam_beat_sgd();
    test_adam_first_step_is_lr();
    test_weight_decay_shrinks_weights_not_biases();
    test_lr_decay_schedule();
    test_clip_norm_bounds_update();
    test_cross_entropy_needs_softmax_or_sigmoid();
    test_invalid_optimizer_fields_rejected();
    test_divergence_guard_stops_training();
    test_softmax_ce_adam_beats_sigmoid_mse_sgd();
    return finish("optim");
}
