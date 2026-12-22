#ifndef ACTIVATIONS_H
#define ACTIVATIONS_H

#include "tensor.h"

typedef enum {
    ACTIVATION_RELU,
    ACTIVATION_SOFTMAX,
    ACTIVATION_SIGMOID,
    ACTIVATION_LINEAR
} ActivationType;

typedef struct {
    ActivationType type;
    Tensor* output;
    Tensor* dinputs;
} Activation;

Activation* activation_create(ActivationType type);
void activation_free(Activation* a);
void activation_forward(Activation* a, const Tensor* inputs);
void activation_backward(Activation* a, const Tensor* dvalues);
void activation_summary(const Activation* a);

#endif // ACTIVATIONS_H
