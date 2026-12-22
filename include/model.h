#ifndef MODEL_H
#define MODEL_H

#include "accuracies.h"
#include "layers.h"
#include "losses.h"
#include "optimizers.h"
#include "tensor.h"

typedef struct {
    Layer_Dense** layers;
    int num_layers;
    Loss* loss;
    Optimizer* optimizer;
    Accuracy* accuracy;
} Model;

Model* model_create(Layer_Dense** layers, int num_layers, Loss* loss, Optimizer* optimizer, Accuracy* accuracy);
void model_free(Model* m);
Tensor* model_forward(Model* m, Tensor* X, int training);
void model_fit(Model* m, Tensor* X, Tensor* y, int epochs, int prints);
void model_evaluate(Model* m, Tensor* X, Tensor* y, double* out_loss, double* out_accuracy);
void model_summary(const Model* m);

#endif // MODEL_H
