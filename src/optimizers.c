#include "optimizers.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Creates an SGD optimizer (stochastic gradient descent) with optional momentum.
 *
 * It only stores the settings: momentums are allocated by optimizer_build.
 */
Optimizer* optimizer_sgd_create(double learning_rate, double momentum, double decay) {
    Optimizer* opt = (Optimizer*)xmalloc(sizeof(Optimizer));
    opt->type = OPTIMIZER_SGD;
    opt->learning_rate = learning_rate;
    opt->momentum = momentum;
    opt->decay = decay;
    opt->epsilon = 1e-7;
    opt->beta_1 = 0.9;
    opt->beta_2 = 0.999;
    opt->iterations = 0;
    opt->num_parameters = 0;
    opt->momentums = NULL;
    opt->caches = NULL;
    return opt;
}

/*
 * Creates an Adam optimizer, which gives every parameter its own step size.
 *
 * It only stores the settings: momentums and caches are allocated by optimizer_build.
 */
Optimizer* optimizer_adam_create(double learning_rate, double epsilon, double beta_1, double beta_2, double decay) {
    Optimizer* opt = (Optimizer*)xmalloc(sizeof(Optimizer));
    opt->type = OPTIMIZER_ADAM;
    opt->learning_rate = learning_rate;
    opt->momentum = 0.0;
    opt->decay = decay;
    opt->epsilon = epsilon;
    opt->beta_1 = beta_1;
    opt->beta_2 = beta_2;
    opt->iterations = 0;
    opt->num_parameters = 0;
    opt->momentums = NULL;
    opt->caches = NULL;
    return opt;
}

/*
 * Frees the optimizer, its momentum tensors and, for Adam, its cache tensors.
 */
void optimizer_free(Optimizer* opt) {
    if (opt) {
        if (opt->momentums) {
            for (int i = 0; i < opt->num_parameters; ++i) {
                tensor_free(opt->momentums[i]);
            }
            free(opt->momentums);
        }
        if (opt->caches) {
            for (int i = 0; i < opt->num_parameters; ++i) {
                tensor_free(opt->caches[i]);
            }
            free(opt->caches);
        }
        free(opt);
    }
}

/*
 * Prepares the optimizer state once the parameters exist.
 *
 * Allocates one tensor of zeros per parameter for the momentums (the memory of the past gradients)
 * and, for Adam, one for the caches (the memory of the past squared gradients). iterations restarts at 0.
 */
void optimizer_build(Optimizer* opt, Tensor** parameters, int num_parameters) {
    opt->iterations = 0;
    opt->num_parameters = num_parameters;

    if (opt->momentums) {
        for (int i = 0; i < opt->num_parameters; ++i) tensor_free(opt->momentums[i]);
        free(opt->momentums);
    }
    if (opt->caches) {
        for (int i = 0; i < opt->num_parameters; ++i) tensor_free(opt->caches[i]);
        free(opt->caches);
    }

    opt->momentums = (Tensor**)xmalloc(sizeof(Tensor*) * num_parameters);
    for (int i = 0; i < num_parameters; ++i) {
        opt->momentums[i] = tensor_zeros_like(parameters[i]);
    }

    if (opt->type == OPTIMIZER_ADAM) {
        opt->caches = (Tensor**)xmalloc(sizeof(Tensor*) * num_parameters);
        for (int i = 0; i < num_parameters; ++i) {
            opt->caches[i] = tensor_zeros_like(parameters[i]);
        }
    } else {
        opt->caches = NULL;
    }
}

/*
 * Updates every parameter in place, one step against its gradient.
 *
 * The learning rate shrinks over time: lr = learning_rate / (1 + decay * iterations); then iterations (t) grows by 1.
 * For each value p with gradient g, m its momentum and c its cache:
 *   SGD:  m = momentum * m + lr * g, then p -= m.
 *   Adam: m = beta_1 * m + (1 - beta_1) * g and c = beta_2 * c + (1 - beta_2) * g^2,
 *         corrected for the start (m_hat = m / (1 - beta_1^t), c_hat = c / (1 - beta_2^t)), then p -= lr * m_hat / (sqrt(c_hat) + epsilon).
 */
void optimizer_step(Optimizer* opt, Tensor** parameters, Tensor** gradients, int num_parameters) {
    double current_lr = opt->learning_rate / (1.0 + opt->decay * (double)opt->iterations);
    opt->iterations += 1;

    if (opt->type == OPTIMIZER_SGD) {
        for (int idx = 0; idx < num_parameters; ++idx) {
            Tensor* p = parameters[idx];
            Tensor* g = gradients[idx];
            Tensor* m = opt->momentums[idx];
            double* p_data = p->data;
            const double* g_data = g->data;
            double* m_data = m->data;
            for (int i = 0; i < p->size; ++i) {
                m_data[i] = opt->momentum * m_data[i] + current_lr * g_data[i];
                p_data[i] -= m_data[i];
            }
        }
    } else if (opt->type == OPTIMIZER_ADAM) {
        double beta_1_corr = 1.0 - pow(opt->beta_1, (double)opt->iterations);
        double beta_2_corr = 1.0 - pow(opt->beta_2, (double)opt->iterations);

        for (int idx = 0; idx < num_parameters; ++idx) {
            Tensor* p = parameters[idx];
            Tensor* g = gradients[idx];
            Tensor* m = opt->momentums[idx];
            Tensor* c = opt->caches[idx];
            double* p_data = p->data;
            const double* g_data = g->data;
            double* m_data = m->data;
            double* c_data = c->data;
            for (int i = 0; i < p->size; ++i) {
                double gi = g_data[i];
                m_data[i] = opt->beta_1 * m_data[i] + (1.0 - opt->beta_1) * gi;
                c_data[i] = opt->beta_2 * c_data[i] + (1.0 - opt->beta_2) * (gi * gi);

                double m_hat = m_data[i] / beta_1_corr;
                double c_hat = c_data[i] / beta_2_corr;

                p_data[i] -= current_lr * m_hat / (sqrt(c_hat) + opt->epsilon);
            }
        }
    }
}

/*
 * Prints the name and the settings of the optimizer.
 */
void optimizer_summary(const Optimizer* opt) {
    if (opt->type == OPTIMIZER_SGD) {
        printf("%-30slearning_rate=%g momentum=%g decay=%g\n", "Optimizer_SGD", opt->learning_rate, opt->momentum, opt->decay);
    } else if (opt->type == OPTIMIZER_ADAM) {
        printf("%-30slearning_rate=%g epsilon=%g beta_1=%g beta_2=%g decay=%g\n", "Optimizer_Adam", opt->learning_rate, opt->epsilon, opt->beta_1, opt->beta_2, opt->decay);
    }
}
