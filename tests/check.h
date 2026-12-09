#pragma once
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static int checks;
static int failures;

#define CHECK(cond)                                                          \
    do {                                                                     \
        checks++;                                                            \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

static inline void tmp_path(char *buf, size_t size, const char *name)
{
    const char *dir = getenv("TMPDIR");

    snprintf(buf, size, "%s/brain_%s", dir && *dir ? dir : "/tmp", name);
}

static inline int finish(const char *suite)
{
    if (failures)
        printf("%s: %d of %d checks failed\n", suite, failures, checks);
    else
        printf("%s: %d checks passed\n", suite, checks);
    return failures != 0;
}
