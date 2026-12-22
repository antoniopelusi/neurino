#ifndef OPTIMIZERS_H
#define OPTIMIZERS_H

#include "tensor.h"

typedef enum {
    OPTIMIZER_SGD,
    OPTIMIZER_ADAM
} OptimizerType;

typedef struct {
    OptimizerType type;
    double learning_rate;
    double momentum;
    double decay;
    double epsilon;
    double beta_1;
    double beta_2;

    int iterations;
    int num_parameters;
    Tensor** momentums;
    Tensor** caches;
} Optimizer;

Optimizer* optimizer_sgd_create(double learning_rate, double momentum, double decay);
Optimizer* optimizer_adam_create(double learning_rate, double epsilon, double beta_1, double beta_2, double decay);
void optimizer_free(Optimizer* opt);
void optimizer_build(Optimizer* opt, Tensor** parameters, int num_parameters);
void optimizer_step(Optimizer* opt, Tensor** parameters, Tensor** gradients, int num_parameters);
void optimizer_summary(const Optimizer* opt);

#endif // OPTIMIZERS_H
