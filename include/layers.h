#ifndef LAYERS_H
#define LAYERS_H

#include "activations.h"
#include "tensor.h"

typedef struct {
    Activation* activation;
    int in_features;
    int out_features;
    double dropout;
    double l1;
    double l2;
    double weight_std;
    int parameters;

    Tensor* weights;
    Tensor* biases;
    Tensor* inputs;
    Tensor* output;
    Tensor* mask;

    Tensor* dweights;
    Tensor* dbiases;
    Tensor* dinputs;
} Layer_Dense;

Layer_Dense* layer_dense_create(int out_features, Activation* activation, double dropout, double l1, double l2);
void layer_dense_free(Layer_Dense* l);
void layer_dense_build(Layer_Dense* l, int in_features);
void layer_dense_forward(Layer_Dense* l, Tensor* inputs, int training);
void layer_dense_backward(Layer_Dense* l, const Tensor* dvalues);
void layer_dense_summary(const Layer_Dense* l);

#endif // LAYERS_H
