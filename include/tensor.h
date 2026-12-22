#ifndef TENSOR_H
#define TENSOR_H

#include <stdlib.h>

typedef struct {
    int rows;
    int cols;
    int size;
    double* data;
} Tensor;

void* xmalloc(size_t size);

Tensor* tensor_create(int rows, int cols);
Tensor* tensor_zeros(int rows, int cols);
Tensor* tensor_zeros_like(const Tensor* t);
Tensor* tensor_randn(int rows, int cols, double std);
void tensor_free(Tensor* t);

Tensor* tensor_dot(const Tensor* a, const Tensor* b);
Tensor* tensor_transpose(const Tensor* a);
Tensor* tensor_add_bias(const Tensor* a, const Tensor* bias);
Tensor* tensor_sum_axis0(const Tensor* a);

double tensor_mean(const Tensor* a);
double tensor_std(const Tensor* a);
Tensor* tensor_mean_axis0(const Tensor* a);
Tensor* tensor_std_axis0(const Tensor* a);
double tensor_max_value(const Tensor* a);

Tensor* tensor_add(const Tensor* a, const Tensor* b);
Tensor* tensor_sub(const Tensor* a, const Tensor* b);
Tensor* tensor_mul(const Tensor* a, const Tensor* b);
Tensor* tensor_mul_scalar(const Tensor* a, double s);
Tensor* tensor_div_scalar(const Tensor* a, double s);

Tensor* tensor_abs(const Tensor* a);
Tensor* tensor_sign(const Tensor* a);

Tensor* tensor_relu(const Tensor* a);
Tensor* tensor_relu_backward(const Tensor* output, const Tensor* dvalues);
Tensor* tensor_softmax_forward(const Tensor* inputs);
Tensor* tensor_softmax_backward(const Tensor* output, const Tensor* dvalues);
Tensor* tensor_sigmoid_forward(const Tensor* inputs);
Tensor* tensor_sigmoid_backward(const Tensor* output, const Tensor* dvalues);
Tensor* tensor_dropout_mask(int rows, int cols, double dropout);

Tensor* tensor_slice_columns(const Tensor* t, int start_col, int end_col);

#endif // TENSOR_H
