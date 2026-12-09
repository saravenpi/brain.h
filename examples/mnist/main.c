#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define NB_CLASSES 10
#define IMAGES_MAGIC 0x00000803u
#define LABELS_MAGIC 0x00000801u

typedef struct {
    float *inputs;
    float *targets;
    uint8_t *labels;
    size_t nb_samples;
    size_t input_dim;
} mnist_set_t;

static uint32_t be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static uint8_t *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    uint8_t *buf = NULL;
    long len;

    if (!f)
        return NULL;
    if (fseek(f, 0, SEEK_END) == 0 && (len = ftell(f)) > 0 && fseek(f, 0, SEEK_SET) == 0) {
        buf = malloc((size_t)len);
        if (buf && fread(buf, 1, (size_t)len, f) == (size_t)len)
            *size = (size_t)len;
        else {
            free(buf);
            buf = NULL;
        }
    }
    fclose(f);
    return buf;
}

static void mnist_free(mnist_set_t *set)
{
    free(set->inputs);
    free(set->targets);
    free(set->labels);
    *set = (mnist_set_t){0};
}

static int load_images(mnist_set_t *set, const char *path)
{
    size_t size = 0;
    uint8_t *raw = read_file(path, &size);
    size_t dim;

    if (!raw || size < 16 || be32(raw) != IMAGES_MAGIC) {
        free(raw);
        return -1;
    }
    set->nb_samples = be32(raw + 4);
    set->input_dim = (size_t)be32(raw + 8) * be32(raw + 12);
    dim = set->nb_samples * set->input_dim;
    if (size != 16 + dim)
        goto fail;
    set->inputs = malloc(dim * sizeof(float));
    if (!set->inputs)
        goto fail;
    for (size_t i = 0; i < dim; i++)
        set->inputs[i] = (float)raw[16 + i] / 255.0f;
    free(raw);
    return 0;
fail:
    free(raw);
    return -1;
}

static int load_labels(mnist_set_t *set, const char *path)
{
    size_t size = 0;
    uint8_t *raw = read_file(path, &size);

    if (!raw || size < 8 || be32(raw) != LABELS_MAGIC || be32(raw + 4) != set->nb_samples
        || size != 8 + set->nb_samples) {
        free(raw);
        return -1;
    }
    set->labels = malloc(set->nb_samples);
    set->targets = calloc(set->nb_samples * NB_CLASSES, sizeof(float));
    if (!set->labels || !set->targets) {
        free(raw);
        return -1;
    }
    for (size_t i = 0; i < set->nb_samples; i++) {
        if (raw[8 + i] >= NB_CLASSES) {
            free(raw);
            return -1;
        }
        set->labels[i] = raw[8 + i];
        set->targets[i * NB_CLASSES + set->labels[i]] = 1.0f;
    }
    free(raw);
    return 0;
}

static int mnist_load(mnist_set_t *set, const char *images, const char *labels)
{
    *set = (mnist_set_t){0};
    if (load_images(set, images) != 0 || load_labels(set, labels) != 0) {
        mnist_free(set);
        return -1;
    }
    return 0;
}

static size_t argmax(const float *v, size_t n)
{
    size_t best = 0;

    for (size_t i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return best;
}

static float accuracy(const brain_t *brain, const mnist_set_t *set, int threads,
    size_t confusion[NB_CLASSES][NB_CLASSES])
{
    float *out = malloc(set->nb_samples * NB_CLASSES * sizeof(float));
    size_t hits = 0;

    if (!out || brain_predict_batch(brain, set->inputs, set->nb_samples, out, threads) != 0) {
        free(out);
        return -1.0f;
    }
    for (size_t i = 0; i < set->nb_samples; i++) {
        size_t guess = argmax(out + i * NB_CLASSES, NB_CLASSES);

        hits += guess == set->labels[i];
        if (confusion)
            confusion[set->labels[i]][guess]++;
    }
    free(out);
    return (float)hits / (float)set->nb_samples;
}

static double now(void)
{
    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int parse_arg(int argc, char **argv, int index, long fallback, long max, long *out)
{
    char *end;

    *out = fallback;
    if (argc <= index)
        return 0;
    *out = strtol(argv[index], &end, 10);
    return (*end || *out < 1 || *out > max) ? -1 : 0;
}

static void print_confusion(size_t confusion[NB_CLASSES][NB_CLASSES])
{
    printf("\nconfusion matrix on the test set (row = truth, column = guess)\n     ");
    for (size_t c = 0; c < NB_CLASSES; c++)
        printf("%5zu", c);
    printf("\n");
    for (size_t r = 0; r < NB_CLASSES; r++) {
        printf("%4zu ", r);
        for (size_t c = 0; c < NB_CLASSES; c++)
            printf("%5zu", confusion[r][c]);
        printf("\n");
    }
}

typedef struct {
    const brain_t *brain;
    const mnist_set_t *train;
    const mnist_set_t *test;
    int threads;
    double start;
} progress_t;

static int report_epoch(const brain_epoch_info_t *info, void *user)
{
    progress_t *p = user;
    double stamp = now();

    float train_acc = accuracy(p->brain, p->train, p->threads, NULL);
    float test_acc = accuracy(p->brain, p->test, p->threads, NULL);

    if (train_acc < 0.0f || test_acc < 0.0f) {
        fprintf(stderr, "cannot score epoch %zu: %s\n", info->epoch, brain_last_error());
        return 1;
    }
    printf("epoch %2zu  loss %.4f  val %.4f  train %.2f%%  test %.2f%%  %.2fs\n", info->epoch,
        info->train_loss, info->val_loss, 100.0 * train_acc, 100.0 * test_acc, stamp - p->start);
    p->start = now();
    return 0;
}

static int run(mnist_set_t *train, mnist_set_t *test, long epochs, long threads)
{
    brain_layer_spec_t specs[] = {
        {.size = train->input_dim, .activation = BRAIN_ACT_LINEAR},
        {.size = 128, .activation = BRAIN_ACT_RELU},
        {.size = 64, .activation = BRAIN_ACT_RELU},
        {.size = NB_CLASSES, .activation = BRAIN_ACT_SOFTMAX},
    };
    brain_dataset_t data = {
        .inputs = train->inputs,
        .targets = train->targets,
        .nb_samples = train->nb_samples,
        .input_dim = train->input_dim,
        .output_dim = NB_CLASSES,
    };
    progress_t progress = {.train = train, .test = test, .threads = (int)threads};
    brain_train_cfg_t cfg = {
        .epochs = (size_t)epochs,
        .batch_size = 64,
        .learning_rate = 0.001f,
        .max_threads = (int)threads,
        .log_path = "mnist.log",
        .seed = 42,
        .loss = BRAIN_LOSS_CROSS_ENTROPY,
        .optimizer = BRAIN_OPT_ADAM,
        .validation_split = 0.1f,
        .patience = 3,
        .on_epoch = report_epoch,
        .user = &progress,
    };
    static size_t confusion[NB_CLASSES][NB_CLASSES];
    brain_t *brain = brain_create(specs, sizeof specs / sizeof specs[0]);
    brain_t *loaded;
    float loss;
    float baseline;

    if (!brain)
        return -1;
    brain_randomize(brain, 42);
    progress.brain = brain;
    printf("%zu train, %zu test, %ld threads\n", train->nb_samples, test->nb_samples, threads);
    baseline = accuracy(brain, test, (int)threads, NULL);
    if (baseline < 0.0f) {
        fprintf(stderr, "cannot score the test set: %s\n", brain_last_error());
        brain_free(brain);
        return -1;
    }
    printf("untrained: test accuracy %.2f%%\n", 100.0 * baseline);
    progress.start = now();
    if (brain_train(brain, &data, &cfg, &loss) != 0) {
        fprintf(stderr, "training failed: %s\n", brain_last_error());
        brain_free(brain);
        return -1;
    }
    if (accuracy(brain, test, (int)threads, confusion) < 0.0f) {
        fprintf(stderr, "cannot score the test set: %s\n", brain_last_error());
        brain_free(brain);
        return -1;
    }
    print_confusion(confusion);
    if (brain_save(brain, "mnist.brain") != 0 || !(loaded = brain_load("mnist.brain"))) {
        brain_free(brain);
        return -1;
    }
    baseline = accuracy(loaded, test, (int)threads, NULL);
    printf("\nreloaded mnist.brain: test accuracy %.2f%%\n", 100.0 * baseline);
    brain_free(loaded);
    brain_free(brain);
    return 0;
}

int main(int argc, char **argv)
{
    mnist_set_t train;
    mnist_set_t test;
    long epochs;
    long threads;
    int status = 1;

    if (parse_arg(argc, argv, 1, 15, 1000, &epochs) != 0
        || parse_arg(argc, argv, 2, 8, 256, &threads) != 0) {
        fprintf(stderr, "usage: %s [epochs 1-1000] [threads 1-256]\n", argv[0]);
        return 2;
    }
    if (mnist_load(&train, "data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte") != 0
        || mnist_load(&test, "data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte") != 0) {
        fprintf(stderr, "cannot load the MNIST files from data/, run: make data\n");
        mnist_free(&train);
        return 1;
    }
    if (train.input_dim != test.input_dim)
        fprintf(stderr, "train and test images differ in size\n");
    else {
        remove("mnist.log");
        status = run(&train, &test, epochs, threads) == 0 ? 0 : 1;
    }
    mnist_free(&train);
    mnist_free(&test);
    return status;
}
