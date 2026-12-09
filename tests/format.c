#define BRAIN_IMPLEMENTATION
#include "brain.h"
#include "check.h"
#include <math.h>
#include <string.h>

#define FILE_MAX 4096

static const brain_layer_spec_t SMALL[] = {
    {2, BRAIN_ACT_LINEAR},
    {3, BRAIN_ACT_RELU},
    {2, BRAIN_ACT_TANH},
};

static const brain_layer_spec_t MNIST[] = {
    {784, BRAIN_ACT_RELU},
    {128, BRAIN_ACT_RELU},
    {64, BRAIN_ACT_RELU},
    {10, BRAIN_ACT_LINEAR},
};

static const brain_layer_spec_t PAIR[] = {
    {2, BRAIN_ACT_LINEAR},
    {1, BRAIN_ACT_SIGMOID},
};

static const brain_precision_t PRECISIONS[] = {
    BRAIN_PREC_F32,
    BRAIN_PREC_F16,
    BRAIN_PREC_I8,
};

static const unsigned char V1_FIXTURE[140] = {
    0x42, 0x52, 0x41, 0x49, 0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0xC8, 0xE7, 0xB4, 0xBF, 0x48, 0xAF, 0x98, 0xBF, 0xE6, 0x69, 0x5F, 0x3F,
    0x03, 0x88, 0x71, 0x3F, 0xB8, 0xDE, 0x19, 0xBF, 0x88, 0xC8, 0x0D, 0xBF,
    0x46, 0x27, 0x92, 0x3F, 0x63, 0x64, 0x0F, 0xBD, 0xC5, 0x0E, 0x95, 0xBF,
    0x75, 0xEE, 0x23, 0xBF, 0xF0, 0xE4, 0xFA, 0x3E, 0x9A, 0xB0, 0x7E, 0x3F,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xA0, 0xDB, 0xF5, 0xBD, 0xAE, 0x8D, 0x12, 0xBF,
    0xE8, 0x8C, 0x61, 0xBE, 0xFC, 0xD0, 0x91, 0xBE, 0x38, 0x6D, 0xA8, 0xBE,
    0x8C, 0xF3, 0xD9, 0x3E, 0x68, 0x6B, 0x37, 0xBE, 0x20, 0xE6, 0xAB, 0xBE,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

static const float V1_INPUT[2][3] = {{0.25f, -0.5f, 1.0f}, {1.0f, 1.0f, -1.0f}};
static const float V1_OUTPUT[2][2] = {
    {0x1.b34a7ep-2f, 0x1.7312c4p-2f},
    {0x1.10b5c4p-2f, 0x1.f9852cp-2f},
};

static const unsigned char DUMP_F32[48] = {
    0x42, 0x52, 0x41, 0x49, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x1D, 0xDC, 0xB4, 0xBF,
    0x55, 0x5E, 0x8D, 0xBF, 0x00, 0x00, 0x00, 0x00, 0x74, 0x0F, 0x8D, 0x41,
};

static const unsigned char DUMP_I8[47] = {
    0x42, 0x52, 0x41, 0x49, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xAE, 0x48, 0x36, 0x3C,
    0x00, 0x00, 0x00, 0x00, 0x81, 0x9D, 0x00, 0x56, 0x2F, 0xF8, 0x6F,
};

static char path[256];
static uint32_t rng_state = 12345u;

static uint32_t next_random(void)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state;
}

static void put_u32(unsigned char *buf, size_t at, uint32_t v)
{
    for (size_t i = 0; i < 4; i++)
        buf[at + i] = (unsigned char)(v >> (8 * i));
}

static size_t read_file(unsigned char *buf)
{
    FILE *f = fopen(path, "rb");
    size_t n = f ? fread(buf, 1, FILE_MAX, f) : 0;

    if (f)
        fclose(f);
    return n;
}

static uint64_t file_size(void)
{
    FILE *f = fopen(path, "rb");
    long n;

    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fclose(f);
    return (uint64_t)n;
}

static void write_file(const unsigned char *buf, size_t n)
{
    FILE *f = fopen(path, "wb");

    CHECK(f != NULL);
    if (f) {
        CHECK(fwrite(buf, 1, n, f) == n);
        fclose(f);
    }
}

static int exists(const char *file)
{
    FILE *f = fopen(file, "rb");

    if (f)
        fclose(f);
    return f != NULL;
}

static int loads(void)
{
    brain_t *brain = brain_load(path);
    int ok = brain != NULL;

    brain_free(brain);
    return ok;
}

static void fix_crc(unsigned char *buf, size_t n)
{
    put_u32(buf, n - 4, brain_crc32(0, buf, n - 4));
}

static brain_t *small_brain(uint32_t seed)
{
    brain_t *brain = brain_create(SMALL, 3);

    brain_randomize(brain, seed);
    return brain;
}

static size_t save_and_read(const brain_t *brain, brain_precision_t precision,
    unsigned char *buf)
{
    CHECK(brain_save_as(brain, path, precision) == 0);
    return read_file(buf);
}

static uint64_t expected_size(const brain_layer_spec_t *specs, size_t n,
    brain_precision_t precision)
{
    uint64_t params = 0;
    uint64_t layers = n - 1;

    for (size_t i = 0; i + 1 < n; i++)
        params += (uint64_t)specs[i].size * specs[i + 1].size + specs[i + 1].size;
    switch (precision) {
    case BRAIN_PREC_F16:
        return 20 + 8 * n + 2 * params;
    case BRAIN_PREC_I8:
        return 20 + 8 * n + 8 * layers + params;
    default:
        return 20 + 8 * n + 4 * params;
    }
}

static void test_crc_matches_the_check_value(void)
{
    CHECK(brain_crc32(0, (const unsigned char *)"123456789", 9) == 0xCBF43926u);
}

static void test_f32_round_trip_is_bit_exact(void)
{
    brain_t *a = small_brain(3);
    brain_t *b;
    float in[2] = {0.7f, -0.3f};
    float out_a[2];
    float out_b[2];

    CHECK(brain_save(a, path) == 0);
    b = brain_load(path);
    CHECK(b != NULL);
    if (b) {
        for (size_t l = 0; l < a->nb_layers; l++) {
            size_t nw = a->layers[l].in_dim * a->layers[l].out_dim;

            CHECK(memcmp(a->layers[l].w, b->layers[l].w, nw * sizeof(float)) == 0);
            CHECK(memcmp(a->layers[l].b, b->layers[l].b,
                      a->layers[l].out_dim * sizeof(float)) == 0);
        }
        brain_predict(a, in, out_a);
        brain_predict(b, in, out_b);
        CHECK(memcmp(out_a, out_b, sizeof(out_a)) == 0);
    }
    brain_free(b);
    brain_free(a);
}

static void test_every_byte_flip_is_rejected(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *brain = small_brain(4);
    size_t n;

    for (size_t p = 0; p < 3; p++) {
        n = save_and_read(brain, PRECISIONS[p], buf);
        for (size_t i = 0; i < n; i++) {
            unsigned char bad[FILE_MAX];

            memcpy(bad, buf, n);
            bad[i] ^= 0xFF;
            write_file(bad, n);
            CHECK(!loads());
            bad[i] ^= 0x01;
            write_file(bad, n);
            CHECK(!loads());
        }
    }
    brain_free(brain);
}

static void test_every_truncation_is_rejected(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *brain = small_brain(5);
    size_t n;

    for (size_t p = 0; p < 3; p++) {
        n = save_and_read(brain, PRECISIONS[p], buf);
        for (size_t cut = 0; cut < n; cut++) {
            write_file(buf, cut);
            CHECK(!loads());
        }
    }
    brain_free(brain);
}

static void test_trailing_bytes_are_rejected(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *brain = small_brain(6);
    size_t n;

    for (size_t p = 0; p < 3; p++) {
        n = save_and_read(brain, PRECISIONS[p], buf);
        buf[n] = 0;
        write_file(buf, n + 1);
        CHECK(!loads());
        fix_crc(buf, n + 1);
        write_file(buf, n + 1);
        CHECK(!loads());
    }
    brain_free(brain);
}

static void test_v1_fixture_loads_and_predicts_the_same(void)
{
    brain_t *brain;
    float out[2];

    write_file(V1_FIXTURE, sizeof(V1_FIXTURE));
    brain = brain_load(path);
    CHECK(brain != NULL);
    if (brain) {
        CHECK(brain_input_dim(brain) == 3 && brain_output_dim(brain) == 2);
        for (size_t i = 0; i < 2; i++) {
            brain_predict(brain, V1_INPUT[i], out);
            for (size_t k = 0; k < 2; k++)
                CHECK(fabsf(out[k] - V1_OUTPUT[i][k]) <= 1e-6f);
        }
    }
    brain_free(brain);
}

static void test_v1_fixture_with_bad_size_is_rejected(void)
{
    unsigned char buf[sizeof(V1_FIXTURE) + 1];

    memcpy(buf, V1_FIXTURE, sizeof(V1_FIXTURE));
    buf[sizeof(V1_FIXTURE)] = 0;
    write_file(buf, sizeof(V1_FIXTURE) + 1);
    CHECK(!loads());
}

static void test_f16_special_values_encode(void)
{
    const struct {
        float in;
        uint16_t bits;
    } table[] = {
        {0.0f, 0x0000},
        {-0.0f, 0x8000},
        {0.5f, 0x3800},
        {1.0f, 0x3C00},
        {-2.0f, 0xC000},
        {ldexpf(1.0f, -24), 0x0001},
        {ldexpf(1.5f, -25), 0x0001},
        {ldexpf(1.0f, -25), 0x0000},
        {ldexpf(1.0f, -26), 0x0000},
        {ldexpf(1.0f, -15), 0x0200},
        {ldexpf(1.0f, -14), 0x0400},
        {65504.0f, 0x7BFF},
        {65519.0f, 0x7BFF},
        {65520.0f, 0x7C00},
        {1e30f, 0x7C00},
        {-1e30f, 0xFC00},
        {INFINITY, 0x7C00},
        {-INFINITY, 0xFC00},
        {NAN, 0x7E00},
    };

    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++)
        CHECK(brain_f32_to_f16(table[i].in) == table[i].bits);
}

static void test_f16_special_values_decode(void)
{
    const struct {
        uint16_t bits;
        float out;
    } table[] = {
        {0x0000, 0.0f},
        {0x8000, -0.0f},
        {0x0001, 0x1p-24f},
        {0x0200, 0x1p-15f},
        {0x0400, 0x1p-14f},
        {0x3C00, 1.0f},
        {0x7BFF, 65504.0f},
        {0x7C00, INFINITY},
        {0xFC00, -INFINITY},
    };

    for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++)
        CHECK(brain_bits(brain_f16_to_f32(table[i].bits)) ==
            brain_bits(table[i].out));
    CHECK(isnan(brain_f16_to_f32(0x7E00)));
    CHECK(isnan(brain_f16_to_f32(0xFE01)));
}

static void test_f16_every_code_round_trips(void)
{
    for (uint32_t h = 0; h <= 0xFFFFu; h++) {
        float v = brain_f16_to_f32((uint16_t)h);

        if (isnan(v))
            continue;
        CHECK(brain_f32_to_f16(v) == (uint16_t)h);
    }
}

static void test_f16_error_bound_over_random_floats(void)
{
    for (size_t i = 0; i < 200000; i++) {
        float v = brain_float(next_random());
        float back;
        double err;
        double limit;

        if (!isfinite(v))
            continue;
        back = brain_f16_to_f32(brain_f32_to_f16(v));
        if (fabsf(v) >= 65520.0f) {
            CHECK(isinf(back));
            continue;
        }
        err = fabs((double)back - (double)v);
        limit = fmax(fabs((double)v) * 0x1p-11, 0x1p-25);
        CHECK(err <= limit);
    }
}

static void test_f16_round_trip_within_bound_on_a_network(void)
{
    brain_t *a = small_brain(9);
    brain_t *b;
    size_t n;
    unsigned char buf[FILE_MAX];

    for (size_t l = 0; l < a->nb_layers; l++) {
        a->layers[l].b[0] = 0.1f * (float)l - 0.2f;
    }
    n = save_and_read(a, BRAIN_PREC_F16, buf);
    CHECK(n == expected_size(SMALL, 3, BRAIN_PREC_F16));
    b = brain_load(path);
    CHECK(b != NULL);
    if (b) {
        for (size_t l = 0; l < a->nb_layers; l++) {
            size_t nw = a->layers[l].in_dim * a->layers[l].out_dim;

            for (size_t k = 0; k < nw; k++) {
                double err = fabs((double)b->layers[l].w[k] - (double)a->layers[l].w[k]);
                double limit = fmax(fabs((double)a->layers[l].w[k]) * 0x1p-11, 0x1p-25);

                CHECK(err <= limit);
            }
            for (size_t k = 0; k < a->layers[l].out_dim; k++) {
                double err = fabs((double)b->layers[l].b[k] - (double)a->layers[l].b[k]);
                double limit = fmax(fabs((double)a->layers[l].b[k]) * 0x1p-11, 0x1p-25);

                CHECK(err <= limit);
            }
        }
    }
    brain_free(b);
    brain_free(a);
}

static float layer_peak(const float *v, size_t n)
{
    float peak = 0.0f;

    for (size_t k = 0; k < n; k++)
        if (fabsf(v[k]) > peak)
            peak = fabsf(v[k]);
    return peak;
}

static void test_i8_round_trip_within_bound_on_a_network(void)
{
    brain_t *a = small_brain(10);
    brain_t *b;
    unsigned char buf[FILE_MAX];

    for (size_t l = 0; l < a->nb_layers; l++)
        for (size_t k = 0; k < a->layers[l].out_dim; k++)
            a->layers[l].b[k] = 0.05f * (float)k - 0.3f * (float)l;
    CHECK(save_and_read(a, BRAIN_PREC_I8, buf) == expected_size(SMALL, 3, BRAIN_PREC_I8));
    b = brain_load(path);
    CHECK(b != NULL);
    if (b) {
        for (size_t l = 0; l < a->nb_layers; l++) {
            size_t nw = a->layers[l].in_dim * a->layers[l].out_dim;
            double w_limit = layer_peak(a->layers[l].w, nw) / 254.0 * 1.0001;
            double b_limit = layer_peak(a->layers[l].b, a->layers[l].out_dim) / 254.0 * 1.0001;

            for (size_t k = 0; k < nw; k++)
                CHECK(fabs((double)b->layers[l].w[k] - (double)a->layers[l].w[k]) <= w_limit);
            for (size_t k = 0; k < a->layers[l].out_dim; k++)
                CHECK(fabs((double)b->layers[l].b[k] - (double)a->layers[l].b[k]) <= b_limit);
        }
    }
    brain_free(b);
    brain_free(a);
}

static void test_i8_all_zero_layer_loads_as_zeros(void)
{
    brain_t *a = small_brain(11);
    brain_t *b;
    unsigned char buf[FILE_MAX];
    size_t nw = a->layers[0].in_dim * a->layers[0].out_dim;

    for (size_t k = 0; k < nw; k++)
        a->layers[0].w[k] = 0.0f;
    for (size_t k = 0; k < a->layers[0].out_dim; k++)
        a->layers[0].b[k] = 0.0f;
    save_and_read(a, BRAIN_PREC_I8, buf);
    for (size_t i = 40; i < 48; i++)
        CHECK(buf[i] == 0);
    b = brain_load(path);
    CHECK(b != NULL);
    if (b) {
        for (size_t k = 0; k < nw; k++)
            CHECK(brain_bits(b->layers[0].w[k]) == brain_bits(0.0f));
        for (size_t k = 0; k < b->layers[0].out_dim; k++)
            CHECK(brain_bits(b->layers[0].b[k]) == brain_bits(0.0f));
    }
    brain_free(b);
    brain_free(a);
}

static void test_save_as_rejects_unknown_precision(void)
{
    brain_t *brain = small_brain(12);

    remove(path);
    CHECK(brain_save_as(brain, path, (brain_precision_t)3) == -1);
    CHECK(brain_save_as(brain, path, (brain_precision_t)-1) == -1);
    CHECK(brain_save_as(NULL, path, BRAIN_PREC_F32) == -1);
    CHECK(!exists(path));
    brain_free(brain);
}

static void test_failed_save_keeps_the_previous_file(void)
{
    brain_t *brain = small_brain(13);
    unsigned char before[FILE_MAX];
    unsigned char after[FILE_MAX];
    char tmp[300];
    size_t n = save_and_read(brain, BRAIN_PREC_F32, before);
    float saved = brain->layers[0].w[0];

    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    brain->layers[0].w[0] = NAN;
    CHECK(brain_save_as(brain, path, BRAIN_PREC_I8) == -1);
    brain->layers[0].w[0] = saved;
    CHECK(read_file(after) == n);
    CHECK(memcmp(before, after, n) == 0);
    CHECK(!exists(tmp));
    brain_free(brain);
}

static void test_file_sizes_match_the_format_formulas(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *small = small_brain(14);
    brain_t *big;

    for (size_t p = 0; p < 3; p++) {
        CHECK(save_and_read(small, PRECISIONS[p], buf) ==
            expected_size(SMALL, 3, PRECISIONS[p]));
        big = brain_create(MNIST, 4);
        CHECK(big != NULL);
        if (big) {
            CHECK(brain_save_as(big, path, PRECISIONS[p]) == 0);
            CHECK(file_size() == expected_size(MNIST, 4, PRECISIONS[p]));
        }
        brain_free(big);
    }
    brain_free(small);
}

static void test_v2_validation_with_valid_checksum(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *brain = small_brain(16);
    size_t n = save_and_read(brain, BRAIN_PREC_F32, buf);
    const size_t at[] = {12, 8, 16, 24, 28};
    const uint32_t value[] = {3, 1, 0, 65537, BRAIN_ACT_SOFTMAX + 1};

    for (size_t i = 0; i < 5; i++) {
        unsigned char bad[FILE_MAX];

        memcpy(bad, buf, n);
        put_u32(bad, at[i], value[i]);
        fix_crc(bad, n);
        write_file(bad, n);
        CHECK(!loads());
    }
    brain_free(brain);
}

static void test_i8_scale_and_value_validation_with_valid_checksum(void)
{
    unsigned char buf[FILE_MAX];
    brain_t *brain = small_brain(17);
    size_t n = save_and_read(brain, BRAIN_PREC_I8, buf);
    const uint32_t bad_scale[] = {0xBF800000u, 0x7FC00000u, 0x7F800000u};

    for (size_t i = 0; i < 3; i++) {
        unsigned char bad[FILE_MAX];

        memcpy(bad, buf, n);
        put_u32(bad, 40, bad_scale[i]);
        fix_crc(bad, n);
        write_file(bad, n);
        CHECK(!loads());
    }
    buf[48] = 0x80;
    fix_crc(buf, n);
    write_file(buf, n);
    CHECK(!loads());
    brain_free(brain);
}

static void test_dump_of_the_two_one_network_matches_the_doc(void)
{
    brain_t *brain = brain_create(PAIR, 2);
    unsigned char buf[FILE_MAX];
    size_t n;

    brain_randomize(brain, 7);
    n = save_and_read(brain, BRAIN_PREC_F32, buf);
    CHECK(n == sizeof(DUMP_F32));
    CHECK(n == sizeof(DUMP_F32) && memcmp(buf, DUMP_F32, sizeof(DUMP_F32)) == 0);
    n = save_and_read(brain, BRAIN_PREC_I8, buf);
    CHECK(n == sizeof(DUMP_I8));
    CHECK(n == sizeof(DUMP_I8) && memcmp(buf, DUMP_I8, sizeof(DUMP_I8)) == 0);
    brain_free(brain);
}

int main(void)
{
    tmp_path(path, sizeof(path), "format.bin");
    test_crc_matches_the_check_value();
    test_f32_round_trip_is_bit_exact();
    test_every_byte_flip_is_rejected();
    test_every_truncation_is_rejected();
    test_trailing_bytes_are_rejected();
    test_v1_fixture_loads_and_predicts_the_same();
    test_v1_fixture_with_bad_size_is_rejected();
    test_f16_special_values_encode();
    test_f16_special_values_decode();
    test_f16_every_code_round_trips();
    test_f16_error_bound_over_random_floats();
    test_f16_round_trip_within_bound_on_a_network();
    test_i8_round_trip_within_bound_on_a_network();
    test_i8_all_zero_layer_loads_as_zeros();
    test_save_as_rejects_unknown_precision();
    test_failed_save_keeps_the_previous_file();
    test_file_sizes_match_the_format_formulas();
    test_v2_validation_with_valid_checksum();
    test_i8_scale_and_value_validation_with_valid_checksum();
    test_dump_of_the_two_one_network_matches_the_doc();
    remove(path);
    return finish("format");
}
