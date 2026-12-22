#ifndef LOSSES_H
#define LOSSES_H

#include "tensor.h"

typedef enum {
    LOSS_CATEGORICAL_CROSSENTROPY,
    LOSS_BINARY_CROSSENTROPY,
    LOSS_MEAN_SQUARED_ERROR,
    LOSS_MEAN_ABSOLUTE_ERROR
} LossType;

typedef struct {
    LossType type;
    Tensor* dinputs;
} Loss;

Loss* loss_create(LossType type);
void loss_free(Loss* l);
int loss_out_features(const Loss* l, const Tensor* y_true);
double loss_forward(Loss* l, const Tensor* y_pred, const Tensor* y_true);
void loss_backward(Loss* l, const Tensor* y_pred, const Tensor* y_true);
void loss_summary(const Loss* l);

#endif // LOSSES_H
