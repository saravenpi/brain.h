#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <string.h>

#define FILE_MAX 4096

static const brain_layer_spec_t SPECS[] = {
    {3, BRAIN_ACT_LINEAR},
    {5, BRAIN_ACT_RELU},
    {4, BRAIN_ACT_LEAKY_RELU},
    {4, BRAIN_ACT_TANH},
    {2, BRAIN_ACT_SIGMOID},
};

static char path[256];

static brain_t *make_brain(void)
{
    brain_t *brain = brain_create(SPECS, 5);

    brain_randomize(brain, 11);
    return brain;
}

static size_t read_bytes(unsigned char *buf)
{
    FILE *f = fopen(path, "rb");
    size_t n = f ? fread(buf, 1, FILE_MAX, f) : 0;

    if (f)
        fclose(f);
    return n;
}

static void write_bytes(const unsigned char *buf, size_t n)
{
    FILE *f = fopen(path, "wb");

    CHECK(f != NULL);
    if (f) {
        CHECK(fwrite(buf, 1, n, f) == n);
        fclose(f);
    }
}

static void put_u32(unsigned char *buf, size_t at, uint32_t v)
{
    for (size_t i = 0; i < 4; i++)
        buf[at + i] = (unsigned char)(v >> (8 * i));
}

static int loads(void)
{
    brain_t *brain = brain_load(path);
    int ok = brain != NULL;

    brain_free(brain);
    return ok;
}

static size_t save_valid(unsigned char *buf)
{
    brain_t *brain = make_brain();

    CHECK(brain_save(brain, path) == 0);
    brain_free(brain);
    return read_bytes(buf);
}

static void test_round_trip_predicts_the_same(void)
{
    const float in[][3] = {{0.3f, -0.8f, 0.5f}, {-1.0f, 0.0f, 1.0f}};
    brain_t *a = make_brain();
    brain_t *b;
    float out_a[2];
    float out_b[2];

    CHECK(brain_save(a, path) == 0);
    b = brain_load(path);
    CHECK(b != NULL);
    if (b) {
        CHECK(brain_input_dim(b) == 3 && brain_output_dim(b) == 2);
        for (size_t i = 0; i < 2; i++) {
            brain_predict(a, in[i], out_a);
            brain_predict(b, in[i], out_b);
            CHECK(memcmp(out_a, out_b, sizeof(out_a)) == 0);
        }
    }
    brain_free(a);
    brain_free(b);
}

static void test_load_rejects_missing_file(void)
{
    remove(path);
    CHECK(brain_load(path) == NULL);
}

static void test_load_rejects_empty_file(void)
{
    unsigned char none[1];

    write_bytes(none, 0);
    CHECK(!loads());
}

static void test_load_rejects_bad_magic(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);

    buf[0] = 'X';
    write_bytes(buf, n);
    CHECK(!loads());
}

static void test_load_rejects_bad_version(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);

    put_u32(buf, 4, 3);
    write_bytes(buf, n);
    CHECK(!loads());
}

static void test_load_rejects_bad_layer_counts(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);
    const uint32_t counts[] = {0, 1, 1026, 0xFFFFFFFFu};

    for (size_t i = 0; i < 4; i++) {
        put_u32(buf, 8, counts[i]);
        write_bytes(buf, n);
        CHECK(!loads());
    }
}

static void test_load_rejects_bad_activation_id(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);

    put_u32(buf, 28, 99);
    write_bytes(buf, n);
    CHECK(!loads());
}

static void test_load_rejects_every_truncation(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);

    for (size_t cut = 0; cut < n; cut++) {
        write_bytes(buf, cut);
        CHECK(!loads());
    }
}

static void test_load_rejects_bad_sizes_and_activations(void)
{
    unsigned char good[FILE_MAX];
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(good);
    const size_t at[] = {16, 24, 24, 28};
    const uint32_t value[] = {0, 0, 65537, BRAIN_ACT_SOFTMAX + 1};

    for (size_t i = 0; i < 4; i++) {
        memcpy(buf, good, n);
        put_u32(buf, at[i], value[i]);
        write_bytes(buf, n);
        CHECK(!loads());
    }
}

static void test_load_then_save_is_byte_identical(void)
{
    char copy[256];
    unsigned char first[FILE_MAX];
    unsigned char second[FILE_MAX];
    size_t n = save_valid(first);
    brain_t *brain = brain_load(path);
    size_t m;
    FILE *f;

    tmp_path(copy, sizeof(copy), "persistence_copy.bin");
    CHECK(brain != NULL);
    if (!brain)
        return;
    CHECK(brain_save(brain, copy) == 0);
    brain_free(brain);
    f = fopen(copy, "rb");
    m = f ? fread(second, 1, FILE_MAX, f) : 0;
    if (f)
        fclose(f);
    remove(copy);
    CHECK(m == n);
    CHECK(memcmp(first, second, n) == 0);
}

static void test_load_rejects_trailing_bytes(void)
{
    unsigned char buf[FILE_MAX];
    size_t n = save_valid(buf);

    buf[n] = 0;
    write_bytes(buf, n + 1);
    CHECK(!loads());
}

static void test_load_rejects_huge_claim_in_tiny_file(void)
{
    unsigned char buf[28];

    memcpy(buf, "BRAI", 4);
    put_u32(buf, 4, 1);
    put_u32(buf, 8, 2);
    put_u32(buf, 12, 65536);
    put_u32(buf, 16, 0);
    put_u32(buf, 20, 65536);
    put_u32(buf, 24, 1);
    write_bytes(buf, sizeof(buf));
    CHECK(!loads());
}

static void test_save_and_load_reject_bad_arguments(void)
{
    brain_t *brain = make_brain();

    CHECK(brain_save(NULL, path) == -1);
    CHECK(brain_save(brain, NULL) == -1);
    CHECK(brain_save(brain, "/nonexistent-dir/x.brain") == -1);
    CHECK(brain_load(NULL) == NULL);
    brain_free(brain);
}

static int exists(const char *file)
{
    FILE *f = fopen(file, "rb");

    if (f)
        fclose(f);
    return f != NULL;
}

static void test_save_leaves_no_temp_file(void)
{
    brain_t *brain = make_brain();
    char tmp[300];

    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    CHECK(brain_save(brain, path) == 0);
    CHECK(exists(path));
    CHECK(!exists(tmp));
    brain_free(brain);
}

static void test_failed_rename_removes_the_temp_file(void)
{
    brain_t *brain = make_brain();

    CHECK(brain_save(brain, ".") == -1);
    CHECK(!exists("..tmp"));
    brain_free(brain);
}

static void test_save_replaces_an_existing_file(void)
{
    brain_t *a = make_brain();
    brain_t *b = brain_create(SPECS, 5);
    brain_t *back;
    float in[3] = {0.5f, -0.25f, 1.0f};
    float want[2];
    float got[2];

    brain_randomize(b, 99);
    CHECK(brain_save(a, path) == 0);
    CHECK(brain_save(b, path) == 0);
    back = brain_load(path);
    CHECK(back != NULL);
    if (back) {
        brain_predict(b, in, want);
        brain_predict(back, in, got);
        CHECK(memcmp(want, got, sizeof(want)) == 0);
    }
    brain_free(back);
    brain_free(a);
    brain_free(b);
}

int main(void)
{
    tmp_path(path, sizeof(path), "persistence.bin");
    test_round_trip_predicts_the_same();
    test_load_rejects_missing_file();
    test_load_rejects_empty_file();
    test_load_rejects_bad_magic();
    test_load_rejects_bad_version();
    test_load_rejects_bad_layer_counts();
    test_load_rejects_bad_activation_id();
    test_load_rejects_bad_sizes_and_activations();
    test_load_rejects_every_truncation();
    test_load_rejects_trailing_bytes();
    test_load_rejects_huge_claim_in_tiny_file();
    test_load_then_save_is_byte_identical();
    test_save_and_load_reject_bad_arguments();
    test_save_leaves_no_temp_file();
    test_failed_rename_removes_the_temp_file();
    test_save_replaces_an_existing_file();
    remove(path);
    return finish("persistence");
}
