#include "losses.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Creates a loss of the given type (categorical or binary crossentropy, mean squared or mean absolute error).
 *
 * It only stores the type: dinputs is filled by loss_backward.
 */
Loss* loss_create(LossType type) {
    Loss* l = (Loss*)xmalloc(sizeof(Loss));
    l->type = type;
    l->dinputs = NULL;
    return l;
}

/*
 * Frees the loss and its dinputs tensor.
 */
void loss_free(Loss* l) {
    if (l) {
        tensor_free(l->dinputs);
        free(l);
    }
}

/*
 * Returns how many outputs the last layer needs.
 *
 * For categorical crossentropy it is the number of classes, max(y_true) + 1, since the classes are 0 ... K-1.
 * For the other losses it is the number of columns of y_true.
 */
int loss_out_features(const Loss* l, const Tensor* y_true) {
    switch (l->type) {
        case LOSS_CATEGORICAL_CROSSENTROPY:
            return (int)tensor_max_value(y_true) + 1;
        case LOSS_BINARY_CROSSENTROPY:
        case LOSS_MEAN_SQUARED_ERROR:
        case LOSS_MEAN_ABSOLUTE_ERROR:
            return y_true->cols;
    }
    return 1;
}

/*
 * Returns one number: the mean error between the predictions y_pred and the targets y_true. Lower is better.
 *
 * Categorical crossentropy: mean of -ln(probability given to the true class).
 * Binary crossentropy: mean of -(y ln(p) + (1 - y) ln(1 - p)).
 * Mean squared error: mean of (y_pred - y_true)^2. Mean absolute error: mean of |y_pred - y_true|.
 * The crossentropies clip the probabilities to [1e-7, 1 - 1e-7] so ln never sees 0.
 */
double loss_forward(Loss* l, const Tensor* y_pred, const Tensor* y_true) {
    switch (l->type) {
        case LOSS_CATEGORICAL_CROSSENTROPY: {
            int m = y_pred->rows;
            int n = y_pred->cols;
            const double* y_data = y_true->data;
            const double* p_data = y_pred->data;
            double total_loss = 0.0;
            for (int i = 0; i < m; ++i) {
                int target_class = (int)y_data[i];
                double prob = p_data[i * n + target_class];
                if (prob < 1e-7) prob = 1e-7;
                if (prob > 1.0 - 1e-7) prob = 1.0 - 1e-7;
                total_loss -= log(prob);
            }
            return total_loss / (double)m;
        }
        case LOSS_BINARY_CROSSENTROPY: {
            int size = y_pred->size;
            const double* p_data = y_pred->data;
            const double* y_data = y_true->data;
            double total_loss = 0.0;
            for (int i = 0; i < size; ++i) {
                double p = p_data[i];
                double y = y_data[i];
                if (p < 1e-7) p = 1e-7;
                if (p > 1.0 - 1e-7) p = 1.0 - 1e-7;
                total_loss -= y * log(p) + (1.0 - y) * log(1.0 - p);
            }
            return total_loss / (double)size;
        }
        case LOSS_MEAN_SQUARED_ERROR: {
            Tensor* diff = tensor_sub(y_pred, y_true);
            Tensor* sq = tensor_mul(diff, diff);
            double m = tensor_mean(sq);
            tensor_free(diff);
            tensor_free(sq);
            return m;
        }
        case LOSS_MEAN_ABSOLUTE_ERROR: {
            Tensor* diff = tensor_sub(y_pred, y_true);
            Tensor* ab = tensor_abs(diff);
            double m = tensor_mean(ab);
            tensor_free(diff);
            tensor_free(ab);
            return m;
        }
    }
    return 0.0;
}

/*
 * Computes the gradient of the loss with respect to y_pred and stores it in dinputs: where backpropagation starts.
 *
 * It is the derivative of loss_forward for each prediction, divided by size (the number of elements of y_true) because the loss is a mean:
 * categorical crossentropy -1 / p at the true class and 0 elsewhere, binary crossentropy -y / p + (1 - y) / (1 - p),
 * mean squared error 2 * (y_pred - y_true), mean absolute error sign(y_pred - y_true).
 */
void loss_backward(Loss* l, const Tensor* y_pred, const Tensor* y_true) {
    tensor_free(l->dinputs);
    switch (l->type) {
        case LOSS_CATEGORICAL_CROSSENTROPY: {
            int m = y_pred->rows;
            int n = y_pred->cols;
            l->dinputs = tensor_zeros(m, n);
            const double* y_data = y_true->data;
            const double* p_data = y_pred->data;
            double* d_data = l->dinputs->data;
            int size = y_true->size;
            for (int i = 0; i < m; ++i) {
                int target_class = (int)y_data[i];
                int idx = i * n + target_class;
                double prob = p_data[idx];
                if (prob < 1e-7) prob = 1e-7;
                if (prob > 1.0 - 1e-7) prob = 1.0 - 1e-7;
                d_data[idx] = -1.0 / (prob * (double)size);
            }
            break;
        }
        case LOSS_BINARY_CROSSENTROPY: {
            int size = y_true->size;
            l->dinputs = tensor_zeros_like(y_pred);
            const double* p_data = y_pred->data;
            const double* y_data = y_true->data;
            double* d_data = l->dinputs->data;
            for (int i = 0; i < size; ++i) {
                double p = p_data[i];
                double y = y_data[i];
                if (p < 1e-7) p = 1e-7;
                if (p > 1.0 - 1e-7) p = 1.0 - 1e-7;
                d_data[i] = (-y / p + (1.0 - y) / (1.0 - p)) / (double)size;
            }
            break;
        }
        case LOSS_MEAN_SQUARED_ERROR: {
            Tensor* diff = tensor_sub(y_pred, y_true);
            Tensor* scaled = tensor_mul_scalar(diff, 2.0);
            l->dinputs = tensor_div_scalar(scaled, (double)y_true->size);
            tensor_free(diff);
            tensor_free(scaled);
            break;
        }
        case LOSS_MEAN_ABSOLUTE_ERROR: {
            Tensor* diff = tensor_sub(y_pred, y_true);
            Tensor* s = tensor_sign(diff);
            l->dinputs = tensor_div_scalar(s, (double)y_true->size);
            tensor_free(diff);
            tensor_free(s);
            break;
        }
    }
}

/*
 * Prints the name of the loss.
 */
void loss_summary(const Loss* l) {
    switch (l->type) {
        case LOSS_CATEGORICAL_CROSSENTROPY:
            printf("Loss_CategoricalCrossentropy\n");
            break;
        case LOSS_BINARY_CROSSENTROPY:
            printf("Loss_BinaryCrossentropy\n");
            break;
        case LOSS_MEAN_SQUARED_ERROR:
            printf("Loss_MeanSquaredError\n");
            break;
        case LOSS_MEAN_ABSOLUTE_ERROR:
            printf("Loss_MeanAbsoluteError\n");
            break;
    }
}
