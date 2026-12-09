#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>
#include <string.h>

#define ROWS 40

static float inputs[ROWS * 2];
static float targets[ROWS];
static float noise[ROWS];

typedef struct {
    size_t calls;
    size_t stop_at;
    size_t best_epoch;
    float best_val;
    float last_lr;
    int has_validation;
    int sequential;
} probe_t;

static uint32_t lcg_state = 12345u;

static float lcg(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 16777216.0f;
}

static void fill_data(void)
{
    for (size_t i = 0; i < ROWS; i++) {
        inputs[i * 2] = lcg() * 2.0f - 1.0f;
        inputs[i * 2 + 1] = lcg() * 2.0f - 1.0f;
        targets[i] = 0.5f * inputs[i * 2] - 0.25f * inputs[i * 2 + 1];
        noise[i] = lcg();
    }
}

static brain_dataset_t dataset(const float *tg)
{
    brain_dataset_t d = {inputs, tg, ROWS, 2, 1};

    return d;
}

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {2, BRAIN_ACT_LINEAR},
        {16, BRAIN_ACT_TANH},
        {1, BRAIN_ACT_LINEAR},
    };
    brain_t *brain = brain_create(specs, 3);

    if (brain)
        brain_randomize(brain, 7);
    return brain;
}

static int probe_cb(const brain_epoch_info_t *info, void *user)
{
    probe_t *p = user;

    p->calls++;
    p->sequential &= info->epoch == p->calls;
    p->last_lr = info->learning_rate;
    p->has_validation = info->has_validation;
    if (info->has_validation && info->val_loss < p->best_val) {
        p->best_val = info->val_loss;
        p->best_epoch = info->epoch;
    }
    return p->stop_at && p->calls >= p->stop_at;
}

static brain_train_cfg_t base_cfg(void)
{
    brain_train_cfg_t cfg = {0};

    cfg.epochs = 20;
    cfg.batch_size = 8;
    cfg.learning_rate = 0.05f;
    cfg.max_threads = 1;
    cfg.seed = 99;
    return cfg;
}

static void test_callback_sees_every_epoch(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.sequential = 1, .best_val = INFINITY};

    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, NULL) == 0);
    CHECK(p.calls == 20);
    CHECK(p.sequential);
    CHECK(!p.has_validation);
    CHECK(fabsf(p.last_lr - 0.05f) < 1e-9f);
    brain_free(brain);
}

static void test_callback_can_stop_training(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.stop_at = 3, .sequential = 1, .best_val = INFINITY};
    float loss = -1.0f;

    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, &loss) == 0);
    CHECK(p.calls == 3);
    CHECK(loss >= 0.0f);
    brain_free(brain);
}

static void test_callback_reports_decayed_rate(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.sequential = 1, .best_val = INFINITY};

    cfg.epochs = 3;
    cfg.lr_decay = 0.5f;
    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, NULL) == 0);
    CHECK(fabsf(p.last_lr - 0.05f * 0.25f) < 1e-7f);
    brain_free(brain);
}

static void test_same_seed_gives_same_weights(void)
{
    brain_t *a = make_brain();
    brain_t *b = make_brain();
    brain_t *c = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    float probe[2] = {0.3f, -0.7f};
    float ya;
    float yb;
    float yc;

    CHECK(brain_train(a, &d, &cfg, NULL) == 0);
    CHECK(brain_train(b, &d, &cfg, NULL) == 0);
    cfg.seed = 100;
    CHECK(brain_train(c, &d, &cfg, NULL) == 0);
    brain_predict(a, probe, &ya);
    brain_predict(b, probe, &yb);
    brain_predict(c, probe, &yc);
    CHECK(memcmp(&ya, &yb, sizeof ya) == 0);
    CHECK(memcmp(&ya, &yc, sizeof ya) != 0);
    brain_free(a);
    brain_free(b);
    brain_free(c);
}

static void test_validation_reports_held_out_loss(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.sequential = 1, .best_val = INFINITY};

    cfg.validation_split = 0.25f;
    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, NULL) == 0);
    CHECK(p.calls == 20);
    CHECK(p.has_validation);
    CHECK(isfinite(p.best_val));
    brain_free(brain);
}

static void test_early_stopping_halts_on_noise(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(noise);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.sequential = 1, .best_val = INFINITY};

    cfg.epochs = 2000;
    cfg.batch_size = 4;
    cfg.learning_rate = 0.2f;
    cfg.validation_split = 0.5f;
    cfg.patience = 5;
    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, NULL) == 0);
    CHECK(p.calls < 2000);
    CHECK(p.calls == p.best_epoch + 5);
    brain_free(brain);
}

static void test_zero_patience_never_stops_early(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(noise);
    brain_train_cfg_t cfg = base_cfg();
    probe_t p = {.sequential = 1, .best_val = INFINITY};

    cfg.epochs = 60;
    cfg.batch_size = 4;
    cfg.learning_rate = 0.2f;
    cfg.validation_split = 0.5f;
    cfg.on_epoch = probe_cb;
    cfg.user = &p;
    CHECK(brain_train(brain, &d, &cfg, NULL) == 0);
    CHECK(p.calls == 60);
    brain_free(brain);
}

static void test_bad_validation_split_is_rejected(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();
    float bad[] = {1.0f, -0.1f, 2.0f, NAN};

    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        cfg.validation_split = bad[i];
        CHECK(brain_train(brain, &d, &cfg, NULL) == -1);
        CHECK(strlen(brain_last_error()) > 0);
    }
    brain_free(brain);
}

static void test_last_error_names_the_failure(void)
{
    brain_t *brain = make_brain();
    brain_dataset_t d = dataset(targets);
    brain_train_cfg_t cfg = base_cfg();

    CHECK(brain_create(NULL, 0) == NULL);
    CHECK(strcmp(brain_last_error(), "invalid layer specs") == 0);
    cfg.momentum = 2.0f;
    CHECK(brain_train(brain, &d, &cfg, NULL) == -1);
    CHECK(strcmp(brain_last_error(), "momentum must be in [0, 1)") == 0);
    d.input_dim = 3;
    cfg.momentum = 0.0f;
    CHECK(brain_train(brain, &d, &cfg, NULL) == -1);
    CHECK(strlen(brain_last_error()) > 0);
    brain_free(brain);
}

int main(void)
{
    fill_data();
    test_callback_sees_every_epoch();
    test_callback_can_stop_training();
    test_callback_reports_decayed_rate();
    test_same_seed_gives_same_weights();
    test_validation_reports_held_out_loss();
    test_early_stopping_halts_on_noise();
    test_zero_patience_never_stops_early();
    test_bad_validation_split_is_rejected();
    test_last_error_names_the_failure();
    return finish("trainapi");
}
