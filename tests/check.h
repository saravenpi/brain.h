#pragma once
#include <stdio.h>

static int failures;

static void expect(int ok, const char *what)
{
    if (ok)
        return;
    fprintf(stderr, "FAIL: %s\n", what);
    failures++;
}

static int finish(const char *name)
{
    if (failures == 0)
        printf("ok  %s\n", name);
    return failures ? 1 : 0;
}
