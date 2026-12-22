#include <stdlib.h>

#include "accuracies.h"
#include "activations.h"
#include "layers.h"
#include "losses.h"
#include "model.h"
#include "optimizers.h"
#include "utils.h"

int main(void) {
    set_seed(42);

    Tensor* X_train = NULL;
    Tensor* y_train = NULL;
    Tensor* X_test = NULL;
    Tensor* y_test = NULL;
    load_dataset("california", &X_train, &y_train, &X_test, &y_test);
    normalize(X_train, X_test);

    Layer_Dense** layers = (Layer_Dense**)malloc(sizeof(Layer_Dense*) * 3);
    layers[0] = layer_dense_create(64, activation_create(ACTIVATION_RELU), 0.0, 0.0, 0.0);
    layers[1] = layer_dense_create(64, activation_create(ACTIVATION_RELU), 0.0, 0.0, 0.0);
    layers[2] = layer_dense_create(0, activation_create(ACTIVATION_LINEAR), 0.0, 0.0, 0.0);

    Model* model = model_create(
        layers,
        3,
        loss_create(LOSS_MEAN_SQUARED_ERROR),
        optimizer_adam_create(0.01, 1e-7, 0.9, 0.999, 1e-3),
        accuracy_regression_create(0.1)
    );

    model_fit(model, X_train, y_train, 1000, 100);
    model_evaluate(model, X_test, y_test, NULL, NULL);

    model_free(model);
    tensor_free(X_train);
    tensor_free(y_train);
    tensor_free(X_test);
    tensor_free(y_test);

    return 0;
}
