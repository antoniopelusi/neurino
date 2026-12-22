#include "layers.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Creates a dense layer (every input connected to every output) that is not built yet.
 *
 * It only stores the settings: weights and biases do not exist until layer_dense_build knows in_features.
 * The layer owns its activation. out_features = 0 on the last layer means "set by the loss in model_fit".
 */
Layer_Dense* layer_dense_create(int out_features, Activation* activation, double dropout, double l1, double l2) {
    Layer_Dense* l = (Layer_Dense*)xmalloc(sizeof(Layer_Dense));
    l->activation = activation;
    l->in_features = 0;
    l->out_features = out_features;
    l->dropout = dropout;
    l->l1 = l1;
    l->l2 = l2;
    l->weight_std = 0.0;
    l->parameters = 0;

    l->weights = NULL;
    l->biases = NULL;
    l->inputs = NULL;
    l->output = NULL;
    l->mask = NULL;

    l->dweights = NULL;
    l->dbiases = NULL;
    l->dinputs = NULL;

    return l;
}

/*
 * Frees the layer, its activation and every tensor it owns (weights, biases, output, mask, gradients).
 */
void layer_dense_free(Layer_Dense* l) {
    if (l) {
        if (l->activation) {
            activation_free(l->activation);
        }
        tensor_free(l->weights);
        tensor_free(l->biases);
        tensor_free(l->output);
        tensor_free(l->mask);
        tensor_free(l->dweights);
        tensor_free(l->dbiases);
        tensor_free(l->dinputs);
        free(l);
    }
}

/*
 * Creates the weights and biases once the number of inputs is known.
 *
 * weights are random normal numbers with std = sqrt(2 / (in_features + out_features)) (Glorot initialization):
 * the std shrinks as the layer grows, so the signal keeps a similar size from layer to layer.
 * biases start at 0, and parameters counts both.
 */
void layer_dense_build(Layer_Dense* l, int in_features) {
    l->in_features = in_features;
    l->weight_std = sqrt(2.0 / (double)(in_features + l->out_features));

    tensor_free(l->weights);
    tensor_free(l->biases);

    l->weights = tensor_randn(in_features, l->out_features, l->weight_std);
    l->biases = tensor_zeros(1, l->out_features);
    l->parameters = l->weights->size + l->biases->size;
}

/*
 * Forward pass: computes the output of the layer from its inputs.
 *
 * z = inputs . weights + biases, then output = activation(z).
 * When training, the output is multiplied by a dropout mask that switches off random neurons; otherwise it is a plain copy.
 * It keeps the inputs, because the backward pass needs them.
 */
void layer_dense_forward(Layer_Dense* l, Tensor* inputs, int training) {
    l->inputs = inputs;

    Tensor* dot = tensor_dot(inputs, l->weights);
    Tensor* z = tensor_add_bias(dot, l->biases);
    tensor_free(dot);

    activation_forward(l->activation, z);
    tensor_free(z);

    tensor_free(l->output);
    tensor_free(l->mask);

    if (training) {
        l->mask = tensor_dropout_mask(l->activation->output->rows, l->activation->output->cols, l->dropout);
        l->output = tensor_mul(l->activation->output, l->mask);
    } else {
        l->mask = NULL;
        l->output = tensor_create(l->activation->output->rows, l->activation->output->cols);
        for (int i = 0; i < l->output->size; ++i) {
            l->output->data[i] = l->activation->output->data[i];
        }
    }
}

/*
 * Backward pass: computes the gradients of the weights, biases and inputs from the gradient of the output (dvalues).
 *
 * The chain rule goes through the layer in reverse order:
 *   1. dvalues * mask (dropout), then through the activation derivative gives dact, the gradient of z.
 *   2. dweights = inputs^T . dact, plus l1 * sign(weights) and 2 * l2 * weights if the regularization is on.
 *   3. dbiases = sum of dact over the samples.
 *   4. dinputs = dact . weights^T, which is the dvalues of the previous layer.
 */
void layer_dense_backward(Layer_Dense* l, const Tensor* dvalues) {
    Tensor* act_dvalues = NULL;
    if (l->mask) {
        act_dvalues = tensor_mul(dvalues, l->mask);
    } else {
        act_dvalues = tensor_create(dvalues->rows, dvalues->cols);
        for (int i = 0; i < dvalues->size; ++i) {
            act_dvalues->data[i] = dvalues->data[i];
        }
    }

    activation_backward(l->activation, act_dvalues);
    tensor_free(act_dvalues);

    const Tensor* dact = l->activation->dinputs;

    Tensor* in_T = tensor_transpose(l->inputs);
    Tensor* dweights = tensor_dot(in_T, dact);
    tensor_free(in_T);

    if (l->l1 != 0.0) {
        Tensor* s = tensor_sign(l->weights);
        Tensor* s_scaled = tensor_mul_scalar(s, l->l1);
        Tensor* updated = tensor_add(dweights, s_scaled);
        tensor_free(s);
        tensor_free(s_scaled);
        tensor_free(dweights);
        dweights = updated;
    }

    if (l->l2 != 0.0) {
        Tensor* w_scaled = tensor_mul_scalar(l->weights, 2.0 * l->l2);
        Tensor* updated = tensor_add(dweights, w_scaled);
        tensor_free(w_scaled);
        tensor_free(dweights);
        dweights = updated;
    }

    tensor_free(l->dweights);
    l->dweights = dweights;

    tensor_free(l->dbiases);
    l->dbiases = tensor_sum_axis0(dact);

    tensor_free(l->dinputs);
    Tensor* w_T = tensor_transpose(l->weights);
    l->dinputs = tensor_dot(dact, w_T);
    tensor_free(w_T);
}

/*
 * Prints dropout, l1 and l2 of the layer, then the name of its activation.
 */
void layer_dense_summary(const Layer_Dense* l) {
    printf("%-30sdropout=%g l1=%g l2=%g\n", "Layer_Dense", l->dropout, l->l1, l->l2);
    activation_summary(l->activation);
}
