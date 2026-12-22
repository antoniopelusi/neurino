#include "activations.h"

#include <stdio.h>
#include <stdlib.h>

/*
 * Creates an activation of the given type (ReLU, softmax, sigmoid or linear).
 *
 * It only stores the type: output and dinputs are filled by activation_forward and activation_backward.
 */
Activation* activation_create(ActivationType type) {
    Activation* a = (Activation*)xmalloc(sizeof(Activation));
    a->type = type;
    a->output = NULL;
    a->dinputs = NULL;
    return a;
}

/*
 * Frees the activation and its output and dinputs tensors.
 */
void activation_free(Activation* a) {
    if (a) {
        tensor_free(a->output);
        tensor_free(a->dinputs);
        free(a);
    }
}

/*
 * Applies the activation function to the inputs and stores the result in output.
 *
 * Without it a stack of layers would be a single linear map. The function depends on the type:
 * ReLU max(0, x), softmax e^x / sum(e^x), sigmoid 1 / (1 + e^-x), linear x.
 */
void activation_forward(Activation* a, const Tensor* inputs) {
    tensor_free(a->output);
    switch (a->type) {
        case ACTIVATION_RELU:
            a->output = tensor_relu(inputs);
            break;
        case ACTIVATION_SOFTMAX:
            a->output = tensor_softmax_forward(inputs);
            break;
        case ACTIVATION_SIGMOID:
            a->output = tensor_sigmoid_forward(inputs);
            break;
        case ACTIVATION_LINEAR: {
            a->output = tensor_create(inputs->rows, inputs->cols);
            for (int i = 0; i < inputs->size; ++i) {
                a->output->data[i] = inputs->data[i];
            }
            break;
        }
    }
}

/*
 * Computes the gradient with respect to the inputs of the activation and stores it in dinputs.
 *
 * Chain rule: the incoming gradient dvalues goes through the derivative of the activation, evaluated on the stored output
 * (activation_forward must have run first). ReLU and sigmoid act element by element; softmax mixes the values of each row.
 * For the linear activation the derivative is 1, so dinputs is a copy of dvalues.
 */
void activation_backward(Activation* a, const Tensor* dvalues) {
    tensor_free(a->dinputs);
    switch (a->type) {
        case ACTIVATION_RELU:
            a->dinputs = tensor_relu_backward(a->output, dvalues);
            break;
        case ACTIVATION_SOFTMAX:
            a->dinputs = tensor_softmax_backward(a->output, dvalues);
            break;
        case ACTIVATION_SIGMOID:
            a->dinputs = tensor_sigmoid_backward(a->output, dvalues);
            break;
        case ACTIVATION_LINEAR: {
            a->dinputs = tensor_create(dvalues->rows, dvalues->cols);
            for (int i = 0; i < dvalues->size; ++i) {
                a->dinputs->data[i] = dvalues->data[i];
            }
            break;
        }
    }
}

/*
 * Prints the name of the activation.
 */
void activation_summary(const Activation* a) {
    switch (a->type) {
        case ACTIVATION_RELU:
            printf("Activation_ReLU\n");
            break;
        case ACTIVATION_SOFTMAX:
            printf("Activation_Softmax\n");
            break;
        case ACTIVATION_SIGMOID:
            printf("Activation_Sigmoid\n");
            break;
        case ACTIVATION_LINEAR:
            printf("Activation_Linear\n");
            break;
    }
}
