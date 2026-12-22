#include "accuracies.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Creates a categorical accuracy: the fraction of samples where the most probable class is the true one.
 */
Accuracy* accuracy_categorical_create(void) {
    Accuracy* acc = (Accuracy*)xmalloc(sizeof(Accuracy));
    acc->type = ACCURACY_CATEGORICAL;
    acc->fraction = 0.0;
    acc->tolerance = 0.0;
    return acc;
}

/*
 * Creates a binary accuracy: the fraction of samples where the prediction rounded at 0.5 is the true 0 or 1.
 */
Accuracy* accuracy_binary_create(void) {
    Accuracy* acc = (Accuracy*)xmalloc(sizeof(Accuracy));
    acc->type = ACCURACY_BINARY;
    acc->fraction = 0.0;
    acc->tolerance = 0.0;
    return acc;
}

/*
 * Creates a regression accuracy: the fraction of samples whose error is smaller than a tolerance.
 *
 * Numbers are never exactly equal, so the tolerance is fraction * std(y_true), computed in accuracy_forward.
 */
Accuracy* accuracy_regression_create(double fraction) {
    Accuracy* acc = (Accuracy*)xmalloc(sizeof(Accuracy));
    acc->type = ACCURACY_REGRESSION;
    acc->fraction = fraction;
    acc->tolerance = 0.0;
    return acc;
}

/*
 * Frees the accuracy.
 */
void accuracy_free(Accuracy* acc) {
    if (acc) {
        free(acc);
    }
}

/*
 * Returns the fraction of correct predictions, from 0 to 1. It is a report: training never uses it.
 *
 * Categorical: the column with the highest probability (argmax) equals the true class.
 * Binary: (y_pred > 0.5) equals y_true. Regression: |y_pred - y_true| < tolerance, which is stored in acc->tolerance.
 */
double accuracy_forward(Accuracy* acc, const Tensor* y_pred, const Tensor* y_true) {
    switch (acc->type) {
        case ACCURACY_CATEGORICAL: {
            int m = y_pred->rows;
            int n = y_pred->cols;
            const double* p_data = y_pred->data;
            const double* y_data = y_true->data;
            int correct = 0;
            for (int i = 0; i < m; ++i) {
                int i_n = i * n;
                double max_v = p_data[i_n];
                int max_idx = 0;
                for (int j = 1; j < n; ++j) {
                    double v = p_data[i_n + j];
                    if (v > max_v) {
                        max_v = v;
                        max_idx = j;
                    }
                }
                if (max_idx == (int)y_data[i]) {
                    correct++;
                }
            }
            return (double)correct / (double)m;
        }
        case ACCURACY_BINARY: {
            int size = y_pred->size;
            const double* p_data = y_pred->data;
            const double* y_data = y_true->data;
            int correct = 0;
            for (int i = 0; i < size; ++i) {
                int p_bin = (p_data[i] > 0.5) ? 1 : 0;
                int y_bin = (y_data[i] > 0.5) ? 1 : 0;
                if (p_bin == y_bin) {
                    correct++;
                }
            }
            return (double)correct / (double)size;
        }
        case ACCURACY_REGRESSION: {
            acc->tolerance = acc->fraction * tensor_std(y_true);
            int size = y_pred->size;
            const double* p_data = y_pred->data;
            const double* y_data = y_true->data;
            int correct = 0;
            for (int i = 0; i < size; ++i) {
                if (fabs(p_data[i] - y_data[i]) < acc->tolerance) {
                    correct++;
                }
            }
            return (double)correct / (double)size;
        }
    }
    return 0.0;
}

/*
 * Prints the name of the accuracy and, for regression, its fraction.
 */
void accuracy_summary(const Accuracy* acc) {
    switch (acc->type) {
        case ACCURACY_CATEGORICAL:
            printf("Accuracy_Categorical\n");
            break;
        case ACCURACY_BINARY:
            printf("Accuracy_Binary\n");
            break;
        case ACCURACY_REGRESSION:
            printf("%-30sfraction=%g\n", "Accuracy_Regression", acc->fraction);
            break;
    }
}
