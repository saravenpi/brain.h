#include "brain.h"
#include "check.h"
#include <stdlib.h>
#include <string.h>

#define PATH "persistence_test.brain"
#define MAX_FILE 4096

static brain_t *make_brain(void)
{
    brain_layer_spec_t specs[] = {
        {3, BRAIN_ACT_LINEAR},
        {5, BRAIN_ACT_RELU},
        {4, BRAIN_ACT_LEAKY_RELU},
        {4, BRAIN_ACT_TANH},
        {2, BRAIN_ACT_SIGMOID},
    };
    brain_t *brain = brain_create(specs, 5);

    if (brain)
        brain_randomize(brain, 11);
    return brain;
}

static size_t read_file(unsigned char *buf)
{
    FILE *f = fopen(PATH, "rb");
    size_t n = f ? fread(buf, 1, MAX_FILE, f) : 0;

    if (f)
        fclose(f);
    return n;
}

static void write_file(const unsigned char *buf, size_t n)
{
    FILE *f = fopen(PATH, "wb");

    if (!f)
        return;
    fwrite(buf, 1, n, f);
    fclose(f);
}

static int same_output(brain_t *a, brain_t *b)
{
    const float in[] = {0.3f, -0.8f, 0.5f};
    float out_a[2];
    float out_b[2];

    brain_predict(a, in, out_a);
    brain_predict(b, in, out_b);
    return memcmp(out_a, out_b, sizeof(out_a)) == 0;
}

static void check_roundtrip(void)
{
    brain_t *a = make_brain();
    brain_t *b;

    expect(brain_save(a, PATH) == 0, "save");
    b = brain_load(PATH);
    expect(b != NULL, "load");
    if (b) {
        expect(brain_input_dim(b) == 3 && brain_output_dim(b) == 2,
            "dims survive the roundtrip");
        expect(same_output(a, b), "same output after reload");
        brain_free(b);
    }
    brain_free(a);
}

static int loads_mutated(size_t offset, unsigned char value)
{
    unsigned char buf[MAX_FILE];
    size_t n = read_file(buf);
    brain_t *brain;

    buf[offset] = value;
    write_file(buf, n);
    brain = brain_load(PATH);
    brain_free(brain);
    return brain != NULL;
}

static int loads_truncated(size_t cut)
{
    unsigned char buf[MAX_FILE];
    size_t n = read_file(buf);
    brain_t *brain;

    write_file(buf, n - cut);
    brain = brain_load(PATH);
    brain_free(brain);
    return brain != NULL;
}

static void check_malformed(void)
{
    brain_t *a = make_brain();

    brain_save(a, PATH);
    expect(!loads_mutated(0, 'X'), "reject bad magic");
    brain_save(a, PATH);
    expect(!loads_mutated(4, 9), "reject unknown version");
    brain_save(a, PATH);
    expect(!loads_mutated(8, 1), "reject a single layer");
    brain_save(a, PATH);
    expect(!loads_mutated(11, 0x7f), "reject absurd layer count");
    brain_save(a, PATH);
    expect(!loads_mutated(24, 99), "reject unknown activation");
    brain_save(a, PATH);
    expect(!loads_mutated(20, 0), "reject zero-sized layer");
    brain_save(a, PATH);
    expect(!loads_truncated(4), "reject missing last bias");
    brain_save(a, PATH);
    expect(!loads_truncated(200), "reject truncated weights");
    write_file((const unsigned char *)"BRAI", 4);
    expect(brain_load(PATH) == NULL, "reject header-only file");
    write_file((const unsigned char *)"", 0);
    expect(brain_load(PATH) == NULL, "reject empty file");
    brain_free(a);
}

static void check_bad_arguments(void)
{
    brain_t *a = make_brain();

    expect(brain_save(a, "/nonexistent-dir/x.brain") == -1, "save to bad path");
    expect(brain_save(NULL, PATH) == -1, "save NULL brain");
    expect(brain_save(a, NULL) == -1, "save NULL path");
    expect(brain_load(NULL) == NULL, "load NULL path");
    brain_free(a);
    brain_free(NULL);
}

int main(void)
{
    check_roundtrip();
    check_malformed();
    check_bad_arguments();
    remove(PATH);
    return finish("persistence");
}
