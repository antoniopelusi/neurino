#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "random.h"

#define PI 3.14159265358979323846

/*
 * Returns a random number from a normal distribution with the given mean and standard deviation.
 *
 * Box-Muller transform: from two uniform numbers u1 in (0, 1] and u2 in [0, 1),
 * z = sqrt(-2 * ln(u1)) * cos(2 * pi * u2) is normal with mean 0 and std 1; then it is scaled to mean + z * std.
 */
static double rand_normal(double mean, double std) {
    double u1 = 1.0 - rng_uniform();
    double u2 = rng_uniform();
    double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
    return mean + z0 * std;
}

/*
 * Allocates size bytes, or prints an error and exits if the memory is not available.
 *
 * It is malloc followed by a NULL check, so the callers never need to check.
 */
void* xmalloc(size_t size) {
    void* p = malloc(size);
    if (!p) {
        fprintf(stderr, "Error: out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

/*
 * Allocates a rows x cols tensor with uninitialized data.
 *
 * One struct plus one flat array of rows * cols doubles: element (i, j) is data[i * cols + j] (row-major).
 */
Tensor* tensor_create(int rows, int cols) {
    Tensor* t = (Tensor*)xmalloc(sizeof(Tensor));
    t->rows = rows;
    t->cols = cols;
    t->size = rows * cols;
    t->data = (double*)xmalloc(sizeof(double) * t->size);
    return t;
}

/*
 * Allocates a rows x cols tensor filled with 0.0.
 *
 * Creates the tensor, then writes 0.0 in every element.
 */
Tensor* tensor_zeros(int rows, int cols) {
    Tensor* t = tensor_create(rows, cols);
    for (int i = 0; i < t->size; ++i) {
        t->data[i] = 0.0;
    }
    return t;
}

/*
 * Allocates a tensor of zeros with the same shape as t.
 */
Tensor* tensor_zeros_like(const Tensor* t) {
    return tensor_zeros(t->rows, t->cols);
}

/*
 * Allocates a rows x cols tensor of random numbers with mean 0 and standard deviation std.
 *
 * Every element is a normal random number (rand_normal). It is used to initialize the weights.
 */
Tensor* tensor_randn(int rows, int cols, double std) {
    Tensor* t = tensor_create(rows, cols);
    for (int i = 0; i < t->size; ++i) {
        t->data[i] = rand_normal(0.0, std);
    }
    return t;
}

/*
 * Frees the tensor and its data. Does nothing if t is NULL.
 */
void tensor_free(Tensor* t) {
    if (t) {
        if (t->data) {
            free(t->data);
            t->data = NULL;
        }
        free(t);
    }
}

/*
 * Returns the matrix product C = A . B, with shape (a->rows, b->cols).
 *
 * C[i][j] = sum over p of A[i][p] * B[p][j]: the columns of A must equal the rows of B, otherwise it exits.
 * When B has more than one column, the zero entries of A are skipped, since they add nothing to the sum.
 */
Tensor* tensor_dot(const Tensor* a, const Tensor* b) {
    int m = a->rows;
    int k = a->cols;
    int k2 = b->rows;
    int n = b->cols;
    if (k != k2) {
        fprintf(stderr, "Shape mismatch in dot: (%d, %d) and (%d, %d)\n", m, k, k2, n);
        exit(EXIT_FAILURE);
    }
    Tensor* c = tensor_zeros(m, n);
    const double* a_data = a->data;
    const double* b_data = b->data;
    double* c_data = c->data;

    if (n == 1) {
        for (int i = 0; i < m; ++i) {
            int i_k = i * k;
            double s = 0.0;
            for (int p = 0; p < k; ++p) {
                s += a_data[i_k + p] * b_data[p];
            }
            c_data[i] = s;
        }
        return c;
    }

    for (int i = 0; i < m; ++i) {
        int i_k = i * k;
        int i_n = i * n;
        for (int p = 0; p < k; ++p) {
            double a_ip = a_data[i_k + p];
            if (a_ip == 0.0) continue;
            int p_n = p * n;
            for (int j = 0; j < n; ++j) {
                c_data[i_n + j] += a_ip * b_data[p_n + j];
            }
        }
    }
    return c;
}

/*
 * Returns the transpose A^T: rows and columns swapped.
 *
 * Element (i, j) of A becomes element (j, i), so a (m, n) tensor becomes (n, m).
 */
Tensor* tensor_transpose(const Tensor* a) {
    int m = a->rows;
    int n = a->cols;
    Tensor* t = tensor_create(n, m);
    const double* src = a->data;
    double* dst = t->data;
    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        for (int j = 0; j < n; ++j) {
            dst[j * m + i] = src[i_n + j];
        }
    }
    return t;
}

/*
 * Returns a with the (1, n) bias row added to every row.
 *
 * out[i][j] = a[i][j] + bias[j]: the same bias is broadcast to all the samples.
 */
Tensor* tensor_add_bias(const Tensor* a, const Tensor* bias) {
    int m = a->rows;
    int n = a->cols;
    Tensor* out = tensor_create(m, n);
    const double* a_data = a->data;
    const double* b_data = bias->data;
    double* out_data = out->data;
    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        for (int j = 0; j < n; ++j) {
            out_data[i_n + j] = a_data[i_n + j] + b_data[j];
        }
    }
    return out;
}

/*
 * Returns the (1, n) sum of each column of a.
 *
 * out[j] = sum over i of a[i][j], that is over the samples. It is the gradient of the biases.
 */
Tensor* tensor_sum_axis0(const Tensor* a) {
    int m = a->rows;
    int n = a->cols;
    Tensor* out = tensor_zeros(1, n);
    const double* src = a->data;
    double* dst = out->data;
    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        for (int j = 0; j < n; ++j) {
            dst[j] += src[i_n + j];
        }
    }
    return out;
}

/*
 * Returns the mean of all the elements.
 *
 * The sum of the elements divided by their number.
 */
double tensor_mean(const Tensor* a) {
    double sum = 0.0;
    for (int i = 0; i < a->size; ++i) {
        sum += a->data[i];
    }
    return sum / (double)a->size;
}

/*
 * Returns the standard deviation of all the elements.
 *
 * sqrt(sum((x - mean)^2) / size): how far, on average, the elements are from their mean.
 */
double tensor_std(const Tensor* a) {
    double m = tensor_mean(a);
    double var = 0.0;
    for (int i = 0; i < a->size; ++i) {
        double d = a->data[i] - m;
        var += d * d;
    }
    return sqrt(var / (double)a->size);
}

/*
 * Returns the (1, n) mean of each column of a.
 *
 * The sum of each column divided by the number of rows.
 */
Tensor* tensor_mean_axis0(const Tensor* a) {
    int m = a->rows;
    int n = a->cols;
    Tensor* out = tensor_zeros(1, n);
    const double* src = a->data;
    double* dst = out->data;
    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        for (int j = 0; j < n; ++j) {
            dst[j] += src[i_n + j];
        }
    }
    for (int j = 0; j < n; ++j) {
        dst[j] /= (double)m;
    }
    return out;
}

/*
 * Returns the (1, n) standard deviation of each column of a.
 *
 * For each column: sqrt(sum((x - mean)^2) / rows), using the mean of that column.
 */
Tensor* tensor_std_axis0(const Tensor* a) {
    int m = a->rows;
    int n = a->cols;
    Tensor* means = tensor_mean_axis0(a);
    Tensor* out = tensor_zeros(1, n);
    const double* src = a->data;
    const double* m_data = means->data;
    double* dst = out->data;

    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        for (int j = 0; j < n; ++j) {
            double diff = src[i_n + j] - m_data[j];
            dst[j] += diff * diff;
        }
    }
    for (int j = 0; j < n; ++j) {
        dst[j] = sqrt(dst[j] / (double)m);
    }
    tensor_free(means);
    return out;
}

/*
 * Returns the largest element.
 */
double tensor_max_value(const Tensor* a) {
    double max_v = a->data[0];
    for (int i = 1; i < a->size; ++i) {
        if (a->data[i] > max_v) {
            max_v = a->data[i];
        }
    }
    return max_v;
}

/*
 * Returns the element-wise sum of a and b, which must have the same shape.
 *
 * out[i] = a[i] + b[i].
 */
Tensor* tensor_add(const Tensor* a, const Tensor* b) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = a->data[i] + b->data[i];
    }
    return out;
}

/*
 * Returns the element-wise difference of a and b, which must have the same shape.
 *
 * out[i] = a[i] - b[i].
 */
Tensor* tensor_sub(const Tensor* a, const Tensor* b) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = a->data[i] - b->data[i];
    }
    return out;
}

/*
 * Returns the element-wise product of a and b, which must have the same shape.
 *
 * out[i] = a[i] * b[i]. It is not the matrix product, for that see tensor_dot.
 */
Tensor* tensor_mul(const Tensor* a, const Tensor* b) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = a->data[i] * b->data[i];
    }
    return out;
}

/*
 * Returns a with every element multiplied by the number s.
 */
Tensor* tensor_mul_scalar(const Tensor* a, double s) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = a->data[i] * s;
    }
    return out;
}

/*
 * Returns a with every element divided by the number s.
 */
Tensor* tensor_div_scalar(const Tensor* a, double s) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = a->data[i] / s;
    }
    return out;
}

/*
 * Returns the absolute value of every element.
 */
Tensor* tensor_abs(const Tensor* a) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        out->data[i] = fabs(a->data[i]);
    }
    return out;
}

/*
 * Returns the sign of every element: 1 if positive, -1 if negative, 0 if zero.
 *
 * It is the derivative of the absolute value, used by the L1 regularization and the mean absolute error.
 */
Tensor* tensor_sign(const Tensor* a) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        double x = a->data[i];
        out->data[i] = (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0);
    }
    return out;
}

/*
 * ReLU: returns max(0, x) for every element.
 *
 * Positive values pass unchanged and negative values become 0: this bend is the non-linearity that lets a network learn curves.
 */
Tensor* tensor_relu(const Tensor* a) {
    Tensor* out = tensor_create(a->rows, a->cols);
    for (int i = 0; i < a->size; ++i) {
        double x = a->data[i];
        out->data[i] = (x > 0.0) ? x : 0.0;
    }
    return out;
}

/*
 * Returns the gradient of ReLU: dvalues where the output is positive, 0 elsewhere.
 *
 * The derivative of ReLU is 1 for x > 0 and 0 otherwise, and by the chain rule it multiplies the incoming gradient dvalues.
 * The output is positive exactly where the input was, so the output is enough to know it.
 */
Tensor* tensor_relu_backward(const Tensor* output, const Tensor* dvalues) {
    Tensor* out = tensor_create(output->rows, output->cols);
    for (int i = 0; i < output->size; ++i) {
        out->data[i] = (output->data[i] > 0.0) ? dvalues->data[i] : 0.0;
    }
    return out;
}

/*
 * Softmax: turns every row into probabilities, positive numbers that sum to 1.
 *
 * out[j] = e^x[j] / sum over k of e^x[k]. The row maximum is subtracted from every x first:
 * the result is the same, but e^x can no longer overflow.
 */
Tensor* tensor_softmax_forward(const Tensor* inputs) {
    int m = inputs->rows;
    int n = inputs->cols;
    Tensor* out = tensor_create(m, n);
    const double* src = inputs->data;
    double* dst = out->data;

    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        double row_max = src[i_n];
        for (int j = 1; j < n; ++j) {
            double v = src[i_n + j];
            if (v > row_max) row_max = v;
        }

        double row_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            double e = exp(src[i_n + j] - row_max);
            dst[i_n + j] = e;
            row_sum += e;
        }

        for (int j = 0; j < n; ++j) {
            dst[i_n + j] /= row_sum;
        }
    }
    return out;
}

/*
 * Returns the gradient of softmax with respect to its inputs, row by row.
 *
 * dinputs[j] = output[j] * (dvalues[j] - sum over k of dvalues[k] * output[k]).
 * It is the full softmax derivative (every output depends on every input) multiplied by dvalues, without building the matrix.
 */
Tensor* tensor_softmax_backward(const Tensor* output, const Tensor* dvalues) {
    int m = output->rows;
    int n = output->cols;
    Tensor* out = tensor_create(m, n);
    const double* out_data = output->data;
    const double* d_data = dvalues->data;
    double* dst = out->data;

    for (int i = 0; i < m; ++i) {
        int i_n = i * n;
        double dot_row = 0.0;
        for (int j = 0; j < n; ++j) {
            dot_row += d_data[i_n + j] * out_data[i_n + j];
        }
        for (int j = 0; j < n; ++j) {
            int idx = i_n + j;
            dst[idx] = out_data[idx] * (d_data[idx] - dot_row);
        }
    }
    return out;
}

/*
 * Sigmoid: squeezes every element into (0, 1) as 1 / (1 + e^-x), a probability for binary outputs.
 *
 * Large negative x gives 0 and large positive x gives 1. The inputs are clipped to [-500, 500] so e^-x cannot overflow.
 */
Tensor* tensor_sigmoid_forward(const Tensor* inputs) {
    Tensor* out = tensor_create(inputs->rows, inputs->cols);
    for (int i = 0; i < inputs->size; ++i) {
        double x = inputs->data[i];
        if (x < -500.0) x = -500.0;
        if (x > 500.0) x = 500.0;
        out->data[i] = 1.0 / (1.0 + exp(-x));
    }
    return out;
}

/*
 * Returns the gradient of sigmoid: dvalues * output * (1 - output).
 *
 * The derivative of sigmoid is s * (1 - s), written with the output s already computed.
 * By the chain rule it multiplies the incoming gradient dvalues.
 */
Tensor* tensor_sigmoid_backward(const Tensor* output, const Tensor* dvalues) {
    Tensor* out = tensor_create(output->rows, output->cols);
    for (int i = 0; i < output->size; ++i) {
        double o = output->data[i];
        out->data[i] = dvalues->data[i] * o * (1.0 - o);
    }
    return out;
}

/*
 * Returns a rows x cols mask that switches off random neurons during training.
 *
 * Each element is kept with probability keep = 1 - dropout, and then it is 1 / keep; otherwise it is 0.
 * Dividing by keep leaves the average output unchanged, so nothing needs rescaling when the dropout is off.
 * With dropout <= 0 every element is 1.
 */
Tensor* tensor_dropout_mask(int rows, int cols, double dropout) {
    Tensor* mask = tensor_create(rows, cols);
    if (dropout <= 0.0) {
        for (int i = 0; i < mask->size; ++i) {
            mask->data[i] = 1.0;
        }
        return mask;
    }
    double keep = 1.0 - dropout;
    double scale = 1.0 / keep;
    for (int i = 0; i < mask->size; ++i) {
        double r = rng_uniform();
        mask->data[i] = (r < keep) ? scale : 0.0;
    }
    return mask;
}

/*
 * Returns the columns from start_col (included) to end_col (excluded) of t as a new tensor.
 *
 * Copies those columns of every row. It is used to split a dataset into features X and target y.
 */
Tensor* tensor_slice_columns(const Tensor* t, int start_col, int end_col) {
    int m = t->rows;
    int cols = end_col - start_col;
    Tensor* out = tensor_create(m, cols);
    const double* src = t->data;
    double* dst = out->data;
    int src_cols = t->cols;

    for (int i = 0; i < m; ++i) {
        int i_src = i * src_cols + start_col;
        int i_dst = i * cols;
        for (int j = 0; j < cols; ++j) {
            dst[i_dst + j] = src[i_src + j];
        }
    }
    return out;
}
