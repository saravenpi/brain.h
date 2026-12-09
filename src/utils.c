/*
* Made by saravenpi 2024
* project: brain.h
* file: utils.c
*/

#include "brain_internal.h"
#include <math.h>

void brain_act_apply(
    brain_activation_t act, const float *z, float *a, size_t n)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        for (size_t i = 0; i < n; i++)
            a[i] = 1.0f / (1.0f + expf(-z[i]));
        break;
    case BRAIN_ACT_RELU:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i] > 0.0f ? z[i] : 0.0f;
        break;
    case BRAIN_ACT_LEAKY_RELU:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i] > 0.0f ? z[i] : 0.01f * z[i];
        break;
    case BRAIN_ACT_TANH:
        for (size_t i = 0; i < n; i++)
            a[i] = tanhf(z[i]);
        break;
    case BRAIN_ACT_LINEAR:
    default:
        for (size_t i = 0; i < n; i++)
            a[i] = z[i];
        break;
    }
}

void brain_act_grad(brain_activation_t act, const float *z, const float *a,
    float *delta, size_t n)
{
    switch (act) {
    case BRAIN_ACT_SIGMOID:
        for (size_t i = 0; i < n; i++)
            delta[i] *= a[i] * (1.0f - a[i]);
        break;
    case BRAIN_ACT_RELU:
        for (size_t i = 0; i < n; i++)
            delta[i] *= z[i] > 0.0f ? 1.0f : 0.0f;
        break;
    case BRAIN_ACT_LEAKY_RELU:
        for (size_t i = 0; i < n; i++)
            delta[i] *= z[i] > 0.0f ? 1.0f : 0.01f;
        break;
    case BRAIN_ACT_TANH:
        for (size_t i = 0; i < n; i++)
            delta[i] *= 1.0f - a[i] * a[i];
        break;
    case BRAIN_ACT_LINEAR:
    default:
        break;
    }
}
