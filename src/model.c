#include "model.h"

#include <stdio.h>
#include <stdlib.h>

/*
 * Creates a model from its components: the layers, the loss, the optimizer and the accuracy.
 *
 * It only stores the pointers and takes their ownership: model_free releases them all, including the layers array.
 */
Model* model_create(Layer_Dense** layers, int num_layers, Loss* loss, Optimizer* optimizer, Accuracy* accuracy) {
    Model* m = (Model*)xmalloc(sizeof(Model));
    m->layers = layers;
    m->num_layers = num_layers;
    m->loss = loss;
    m->optimizer = optimizer;
    m->accuracy = accuracy;
    return m;
}

/*
 * Frees the model and everything it owns: layers, loss, optimizer and accuracy.
 */
void model_free(Model* m) {
    if (m) {
        if (m->layers) {
            for (int i = 0; i < m->num_layers; ++i) {
                layer_dense_free(m->layers[i]);
            }
            free(m->layers);
        }
        if (m->loss) {
            loss_free(m->loss);
        }
        if (m->optimizer) {
            optimizer_free(m->optimizer);
        }
        if (m->accuracy) {
            accuracy_free(m->accuracy);
        }
        free(m);
    }
}

/*
 * Runs X through every layer and returns the output of the last one: the predictions y_pred.
 *
 * The output of each layer is the input of the next. training = 1 turns dropout on, 0 turns it off (prediction).
 */
Tensor* model_forward(Model* m, Tensor* X, int training) {
    Tensor* current = X;
    for (int i = 0; i < m->num_layers; ++i) {
        layer_dense_forward(m->layers[i], current, training);
        current = m->layers[i]->output;
    }
    return current;
}

/*
 * Prints the summary of every component, the size of each layer and the total number of parameters.
 *
 * Parameters of a layer = in_features * out_features weights + out_features biases.
 */
void model_summary(const Model* m) {
    for (int i = 0; i < m->num_layers; ++i) {
        layer_dense_summary(m->layers[i]);
    }
    loss_summary(m->loss);
    optimizer_summary(m->optimizer);
    accuracy_summary(m->accuracy);

    int total_params = 0;
    for (int i = 0; i < m->num_layers; ++i) {
        Layer_Dense* l = m->layers[i];
        printf("%-30slayer=%d in_features=%d out_features=%d weight_std=%.4f parameters=%d\n",
               "Model", i + 1, l->in_features, l->out_features, l->weight_std, l->parameters);
        total_params += l->parameters;
    }
    printf("%-30sparameters=%d\n", "Model", total_params);
}

/*
 * Trains the model: builds the network, then repeats forward, backward and update for the given epochs.
 *
 * Setup: the last layer gets its out_features from the loss, every layer is built, the optimizer is built.
 * Each epoch uses the whole dataset: model_forward gives y_pred, loss_backward gives the first gradient,
 * the layers pass it back in reverse order (backpropagation), and optimizer_step moves every weight and bias against its gradient.
 * The loss and accuracy are printed only on `prints` epochs spread over the run: they measure, they never affect the update.
 */
void model_fit(Model* m, Tensor* X, Tensor* y, int epochs, int prints) {
    m->layers[m->num_layers - 1]->out_features = loss_out_features(m->loss, y);

    int in_features = X->cols;
    for (int i = 0; i < m->num_layers; ++i) {
        layer_dense_build(m->layers[i], in_features);
        in_features = m->layers[i]->out_features;
    }

    int num_params = m->num_layers * 2;
    Tensor** parameters = (Tensor**)xmalloc(sizeof(Tensor*) * num_params);
    Tensor** gradients = (Tensor**)xmalloc(sizeof(Tensor*) * num_params);

    for (int i = 0; i < m->num_layers; ++i) {
        parameters[2 * i] = m->layers[i]->weights;
        parameters[2 * i + 1] = m->layers[i]->biases;
    }

    optimizer_build(m->optimizer, parameters, num_params);

    model_summary(m);

    printf("%-30sepochs=%d\n", "fit", epochs);

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        Tensor* y_pred = model_forward(m, X, 1);

        loss_backward(m->loss, y_pred, y);
        const Tensor* dvalues = m->loss->dinputs;

        for (int i = m->num_layers - 1; i >= 0; --i) {
            layer_dense_backward(m->layers[i], dvalues);
            dvalues = m->layers[i]->dinputs;
        }

        for (int i = 0; i < m->num_layers; ++i) {
            gradients[2 * i] = m->layers[i]->dweights;
            gradients[2 * i + 1] = m->layers[i]->dbiases;
        }

        optimizer_step(m->optimizer, parameters, gradients, num_params);

        if (prints > 0 && ((epoch * prints) / epochs > ((epoch - 1) * prints) / epochs)) {
            double loss_val = loss_forward(m->loss, y_pred, y);
            double acc_val = accuracy_forward(m->accuracy, y_pred, y);
            printf("%-30sepoch=%d loss=%.4f accuracy=%.4f tolerance=%.4f\n",
                   "fit", epoch, loss_val, acc_val, m->accuracy->tolerance);
        }
    }

    free(parameters);
    free(gradients);
}

/*
 * Measures the model on the given data (normally the test set) after model_fit: prints the loss, accuracy and tolerance.
 *
 * Runs model_forward with dropout off, then loss_forward and accuracy_forward. The values are also stored in
 * out_loss and out_accuracy, if they are not NULL.
 */
void model_evaluate(Model* m, Tensor* X, Tensor* y, double* out_loss, double* out_accuracy) {
    Tensor* y_pred = model_forward(m, X, 0);

    double loss_val = loss_forward(m->loss, y_pred, y);
    double acc_val = accuracy_forward(m->accuracy, y_pred, y);

    printf("%-30sloss=%.4f accuracy=%.4f tolerance=%.4f\n",
           "evaluate", loss_val, acc_val, m->accuracy->tolerance);

    if (out_loss) *out_loss = loss_val;
    if (out_accuracy) *out_accuracy = acc_val;
}
