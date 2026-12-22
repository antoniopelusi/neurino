#ifndef ACCURACIES_H
#define ACCURACIES_H

#include "tensor.h"

typedef enum {
    ACCURACY_CATEGORICAL,
    ACCURACY_BINARY,
    ACCURACY_REGRESSION
} AccuracyType;

typedef struct {
    AccuracyType type;
    double fraction;
    double tolerance;
} Accuracy;

Accuracy* accuracy_categorical_create(void);
Accuracy* accuracy_binary_create(void);
Accuracy* accuracy_regression_create(double fraction);
void accuracy_free(Accuracy* acc);
double accuracy_forward(Accuracy* acc, const Tensor* y_pred, const Tensor* y_true);
void accuracy_summary(const Accuracy* acc);

#endif // ACCURACIES_H
