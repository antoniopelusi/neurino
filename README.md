<div align="center">
<table>
<tr>
<td align="center" valign="middle">
<h3>
<img src="logo.svg" height="20" align="absmiddle"> Cnapse
      </h3>
<sub>
<code>Neural networks from scratch in pure C</code>
</sub>
<br>
<br>
</td>
</tr>
</table>
<br>
<b>A neural network library in pure C (C11) with zero external runtime dependencies.</b>
<br>
<br>
</div>

Cnapse is essential, and fully functional: tensors, layers, activations, losses, optimizers, accuracies and a model that trains them.

## Contents

1. [Setup](#setup)
2. [Datasets](#datasets)
3. [The library](#the-library)
4. [Modules](#modules)
5. [Fixed constants](#fixed-constants)

---

## Setup

```bash
make
```

Requires `clang` (or `gcc`): compiles the library object files into `build/` with `-O3 -Wall -Wextra -std=c11 -Iinclude -lm`. The library relies solely on the C standard library.

To compile any program in `examples/name.c` into `bin/name`:

```bash
make name
```

## Datasets

```bash
make get_datasets
```

Downloads `mnist`, `california` and `cardio` into `datasets/` (files already present are skipped). Three example programs use them, one per task:

| Program | Source | Dataset | Task |
|---|---|---|---|
| `mnist` | `examples/mnist.c` | `mnist` | multi-class |
| `cardio` | `examples/cardio.c` | `cardio` | binary |
| `california` | `examples/california.c` | `california` | regression |

```bash
make cardio && ./bin/cardio
```

A dataset `name` is two CSV files, `datasets/name_train.csv` and `datasets/name_test.csv`:
- the first row is a header and is skipped (its names are not used);
- every other cell is a number: categorical features must be encoded (one column of 0/1 per category);
- **the last column is the target**, all the others are the features (`target` is the name used in the provided files);
- multi-class targets are the integers `0 … K-1`, binary targets are `0` / `1`.

## The library

### Structure of a network

A run, in order:

```mermaid
flowchart LR
    A["set_seed"] --> B["load_dataset"] --> C["normalize"] --> D["model_create"] --> E["model_fit"] --> F["model_evaluate"]
```

One epoch of `model_fit` (the whole dataset), over `N` layers:

```mermaid
flowchart TB
    X["X"] --> L1["Layer_Dense 1<br/>inputs · weights + biases → Activation → dropout"]
    L1 --> LN["Layer_Dense N<br/>inputs · weights + biases → Activation → dropout"]
    LN --> Y["y_pred"]
    Y --> LB["loss_backward(y_pred, y)"]
    LB --> B1["layer_dense_backward<br/>N → 1, in reverse order"]
    B1 --> O["optimizer_step(parameters, gradients)"]
    O -.->|"updates weights, biases"| L1
    Y -.-> M["loss_forward, accuracy_forward<br/>measure only"]
```

`loss_forward` and `accuracy_forward` do not take part in the update: they measure, in `model_evaluate` and in the progress rows of `model_fit`.

| Module | Role | Key functions | Types / Enums |
|---|---|---|---|
| `tensor.h` / `tensor.c` | hold and transform contiguous 2D buffers | `tensor_dot`, `tensor_transpose`, `tensor_add_bias`, `tensor_sum_axis0`, element-wise ops | `Tensor` |
| `layers.h` / `layers.c` | hold the parameters, transform the data | `layer_dense_create`, `layer_dense_build`, `layer_dense_forward`, `layer_dense_backward`, `layer_dense_summary`, `layer_dense_free` | `Layer_Dense` |
| `activations.h` / `activations.c` | non-linearity, shape of the output | `activation_create`, `activation_forward`, `activation_backward`, `activation_summary`, `activation_free` | `Activation`, `ActivationType` |
| `losses.h` / `losses.c` | measure the error | `loss_create`, `loss_out_features`, `loss_forward`, `loss_backward`, `loss_summary`, `loss_free` | `Loss`, `LossType` |
| `optimizers.h` / `optimizers.c` | change the parameters | `optimizer_sgd_create`, `optimizer_adam_create`, `optimizer_build`, `optimizer_step`, `optimizer_summary`, `optimizer_free` | `Optimizer`, `OptimizerType` |
| `accuracies.h` / `accuracies.c` | report the quality, never affects training | `accuracy_categorical_create`, `accuracy_binary_create`, `accuracy_regression_create`, `accuracy_forward`, `accuracy_summary`, `accuracy_free` | `Accuracy`, `AccuracyType` |
| `model.h` / `model.c` | tie everything together | `model_create`, `model_forward`, `model_fit`, `model_evaluate`, `model_summary`, `model_free` | `Model` |
| `random.h` / `random.c` | generate random numbers | `set_rng_seed`, `rng_uniform` | – |
| `utils.h` / `utils.c` | prepare the data | `set_seed`, `load_dataset`, `normalize` | – |

### Building a network

The order is fixed, from the data to the evaluation:

```c
#include <stdlib.h>

#include "accuracies.h"
#include "activations.h"
#include "layers.h"
#include "losses.h"
#include "model.h"
#include "optimizers.h"
#include "utils.h"

int main(void) {
    set_seed(42);                                                   // 1. seed

    Tensor* X_train = NULL;                                         // 2. data
    Tensor* y_train = NULL;
    Tensor* X_test = NULL;
    Tensor* y_test = NULL;
    load_dataset("mnist", &X_train, &y_train, &X_test, &y_test);
    normalize(X_train, X_test);

    Layer_Dense** layers = (Layer_Dense**)malloc(sizeof(Layer_Dense*) * 2);
    layers[0] = layer_dense_create(128, activation_create(ACTIVATION_RELU), 0.0, 0.0, 0.0);    // hidden: out_features
    layers[1] = layer_dense_create(0, activation_create(ACTIVATION_SOFTMAX), 0.0, 0.0, 0.0);   // last: out_features = 0

    Model* model = model_create(                                    // 3. network
        layers,
        2,
        loss_create(LOSS_CATEGORICAL_CROSSENTROPY),
        optimizer_adam_create(0.005, 1e-7, 0.9, 0.999, 1e-3),
        accuracy_categorical_create()
    );

    model_fit(model, X_train, y_train, 200, 100);                   // 4. train
    model_evaluate(model, X_test, y_test, NULL, NULL);              // 5. measure

    model_free(model);                                              // 6. cleanup
    tensor_free(X_train);
    tensor_free(y_train);
    tensor_free(X_test);
    tensor_free(y_test);

    return 0;
}
```

1. **`set_seed`**: the same seed gives the same initial weights and dropout masks.
2. **`load_dataset`**, then **`normalize`**.
3. **`model_create`** with its components. `layers` go from the input to the output, each with an `activation`: hidden layers are `ACTIVATION_RELU` and set `out_features`, the last layer sets `out_features = 0` (computed automatically) and only the activation that the task needs. `loss` and `accuracy` are chosen by the task (table below); `optimizer` is created via `optimizer_adam_create` or `optimizer_sgd_create`.
4. **`model_fit`**. `model_summary` and `model_evaluate` need a network built by `model_fit`; each `model_fit` builds the network and initializes weights.
5. **`model_evaluate`**, on the test data.
6. **`model_free`** / **`tensor_free`**: frees all allocated memory.

What is computed from the data, so that it is never written:

| Value | Computed from |
|---|---|
| `in_features` of every layer | `X->cols` for the first layer, `out_features` of the previous layer for the others |
| `out_features` of the last layer | the loss and `y` via `loss_out_features` (classes, or columns of `y`) |
| `weights` scale (`weight_std`) | `in_features` and `out_features` of the layer |
| `tolerance` | `fraction` and `y` |
| mean and standard deviation | the train features, in `normalize` |

| Task | Last activation | Loss | Accuracy | `y` |
|---|---|---|---|---|
| Multi-class | `ACTIVATION_SOFTMAX` | `LOSS_CATEGORICAL_CROSSENTROPY` | `accuracy_categorical_create()` | integer classes |
| Binary | `ACTIVATION_SIGMOID` | `LOSS_BINARY_CROSSENTROPY` | `accuracy_binary_create()` | 0 / 1 |
| Regression | `ACTIVATION_LINEAR` | `LOSS_MEAN_SQUARED_ERROR` or `LOSS_MEAN_ABSOLUTE_ERROR` | `accuracy_regression_create(fraction)` | numbers |

### Reading the output

Each module prints its own rows with its summary function. `Model` prints what was computed from the data (`in_features`, `out_features`, `weight_std`, `parameters`) and the measures (`loss`, `accuracy`, `tolerance`). Example, `bin/cardio`:

```
set_seed                      seed=42
load_dataset                  name=cardio train=44800 test=14000 features=11
normalize                     before: mean=1811.8106 std=5630.9501 after: mean=0.0000 std=1.0000
Layer_Dense                   dropout=0 l1=0 l2=0
Activation_ReLU
Layer_Dense                   dropout=0 l1=0 l2=0
Activation_Sigmoid
Loss_BinaryCrossentropy
Optimizer_Adam                learning_rate=0.01 epsilon=1e-07 beta_1=0.9 beta_2=0.999 decay=0.001
Accuracy_Binary
Model                         layer=1 in_features=11 out_features=32 weight_std=0.2157 parameters=384
Model                         layer=2 in_features=32 out_features=1 weight_std=0.2462 parameters=33
Model                         parameters=417
fit                           epochs=300
fit                           epoch=3 loss=0.6716 accuracy=0.5865 tolerance=0.0000
...
fit                           epoch=300 loss=0.5522 accuracy=0.7349 tolerance=0.0000
evaluate                      loss=0.5547 accuracy=0.7298 tolerance=0.0000
```

`fit` rows are measured on the training data (with `dropout` active), `evaluate` on the data it receives.

---

## Modules

In every table: **Arguments** are passed to the function (a value of `0` or `0.0` disables optional regularization/dropout), **Derived** values are computed by the method and stored in the struct.

### `tensor.h` / `tensor.c`

`Tensor` holds a flat 1D contiguous array of doubles (`data`) with 2D dimensions (`rows`, `cols`, `size = rows * cols`).

| Type | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| – | `xmalloc` | `size` | – | `malloc` that prints an error and exits if the allocation fails; used by every `*_create` |
| `Tensor` | `tensor_create` | `rows`, `cols` | `rows`, `cols`, `size`, `data` | allocates flat contiguous 2D buffer |
| | `tensor_zeros` | `rows`, `cols` | – | allocates tensor filled with `0.0` |
| | `tensor_zeros_like` | `t` | – | allocates zero tensor with shape of `t` |
| | `tensor_randn` | `rows`, `cols`, `std` | – | normal distribution scaled by `std` |
| | `tensor_free` | `t` | – | deallocates buffer and struct |
| | `tensor_dot` | `a`, `b` | – | matrix product $A \cdot B$ (`a->rows`, `b->cols`) |
| | `tensor_transpose` | `a` | – | matrix transpose $A^T$ (`a->cols`, `a->rows`) |
| | `tensor_add_bias` | `a`, `bias` | – | broadcasts $(1, N)$ bias across $(M, N)$ rows |
| | `tensor_sum_axis0` | `a` | – | sums over rows, produces $(1, N)$ tensor |
| | `tensor_mean` / `tensor_std` | `a` | – | scalar mean and standard deviation |
| | `tensor_mean_axis0` / `tensor_std_axis0` | `a` | – | per-column mean and standard deviation $(1, N)$ |
| | `tensor_max_value` | `a` | – | maximum value in tensor |
| | `tensor_add` / `tensor_sub` / `tensor_mul` | `a`, `b` | – | element-wise addition, subtraction, multiplication |
| | `tensor_mul_scalar` / `tensor_div_scalar` | `a`, `s` | – | element-wise scalar multiply / divide |
| | `tensor_abs` / `tensor_sign` | `a` | – | element-wise absolute value and sign ($\pm 1$) |
| | `tensor_dropout_mask` | `rows`, `cols`, `dropout` | – | random 0/1 scaled by $1 / (1 - \text{dropout})$ |
| | `tensor_slice_columns` | `t`, `start_col`, `end_col` | – | extracts column sub-matrix |

### `layers.h` / `layers.c`

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Layer_Dense` | `layer_dense_create` | `out_features`, `activation`, `dropout`, `l1`, `l2` | – | stores the arguments; `out_features = 0` on the last layer means "set by the loss" |
| | `layer_dense_build` | `l`, `in_features` | `in_features`, `weight_std`, `weights`, `biases`, `parameters` | `weight_std = √(2 / (in_features + out_features))`; `weights` = `weight_std ·` random normal `(in_features, out_features)`; `biases` = zeros `(1, out_features)`; `parameters` = weights + biases count |
| | `layer_dense_forward` | `l`, `inputs`, `training` | `inputs`, `output`, `mask` (only if `training`) | `activation_forward(inputs · weights + biases)`; `output = activation->output`; if `training`: `keep = 1 - dropout`, `mask` = random 0/1 divided by `keep`, `output = output · mask` |
| | `layer_dense_backward` | `l`, `dvalues` | `dweights`, `dbiases`, `dinputs` | `activation_backward(dvalues · mask)`, then `dact = activation->dinputs`; `dweights = inputsᵀ · dact + l1 · sign(weights) + 2 · l2 · weights`; `dbiases = sum(dact)` over samples; `dinputs = dact · weightsᵀ` |
| | `layer_dense_summary` | `l` | – | prints `dropout`, `l1`, `l2`, then the activation's summary |
| | `layer_dense_free` | `l` | – | frees activation and all owned tensors (`weights`, `biases`, `output`, `mask`, gradients) |

| Argument | Default / Off | How to set it |
|---|---|---|
| `out_features` | `0` | required on hidden layers, `0` on the last one: 16 to 512, usually a power of two; larger for more features and harder tasks (11 features: 32, 784 features: 128); same width or decreasing from layer to layer |
| `dropout` | `0.0` | `0.1` to `0.5` when the training metrics are far better than test ones (overfitting) |
| `l2` | `0.0` | `1e-5` to `1e-3`, shrinks the weights; same use as `dropout` |
| `l1` | `0.0` | `1e-6` to `1e-4`, pushes weights towards zero |

### `activations.h` / `activations.c`

An activation is not a layer: it is the `activation` of a `Layer_Dense`.

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Activation` | `activation_create` | `type` (`ActivationType`) | – | creates activation with given enum type |
| | `activation_forward` | `a`, `inputs` | `output` | applies activation function |
| | `activation_backward` | `a`, `dvalues` | `dinputs` | applies activation derivative to `dvalues` |
| | `activation_summary` | `a` | – | prints the activation name |
| | `activation_free` | `a` | – | frees `output` and `dinputs` tensors |

| `ActivationType` | Use it when | `forward` | `backward` |
|---|---|---|---|
| `ACTIVATION_RELU` | every hidden layer | `output = max(0, inputs)` | `dinputs = dvalues · (output > 0)` |
| `ACTIVATION_SOFTMAX` | last layer, multi-class | `output = e^inputs / sum(e^inputs)` per row, row max subtracted first | `dinputs = output · (dvalues - sum(dvalues · output))` per row |
| `ACTIVATION_SIGMOID` | last layer, binary | `output = 1 / (1 + e^-inputs)`, `inputs` clipped to `[-500, 500]` | `dinputs = dvalues · output · (1 - output)` |
| `ACTIVATION_LINEAR` | last layer, regression | `output = inputs` | `dinputs = dvalues` |

### `losses.h` / `losses.c`

The cross-entropies clip `y_pred` to `[1e-7, 1 - 1e-7]`.

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Loss` | `loss_create` | `type` (`LossType`) | – | creates loss with given enum type |
| | `loss_out_features` | `l`, `y_true` | – | returns the number of outputs the last layer needs |
| | `loss_forward` | `l`, `y_pred`, `y_true` | – | returns one number: mean error over samples |
| | `loss_backward` | `l`, `y_pred`, `y_true` | `dinputs` | gradient with respect to `y_pred` (`size` = elements of `y_true`) |
| | `loss_summary` | `l` | – | prints the loss name |
| | `loss_free` | `l` | – | frees `dinputs` tensor |

| `LossType` | Use it when | `out_features` | `forward` | `backward` |
|---|---|---|---|---|
| `LOSS_CATEGORICAL_CROSSENTROPY` | multi-class, with `ACTIVATION_SOFTMAX` | `max(y_true) + 1` (the classes) | `mean(-log(y_pred[i, y_true[i]]))` | `dinputs = -1 / (y_pred[i, y_true[i]] · size)` at true class, `0` elsewhere |
| `LOSS_BINARY_CROSSENTROPY` | binary, with `ACTIVATION_SIGMOID` | columns of `y_true` | `mean(-(y_true·log(y_pred) + (1-y_true)·log(1-y_pred)))` | `dinputs = (-y_true/y_pred + (1-y_true)/(1-y_pred)) / size` |
| `LOSS_MEAN_SQUARED_ERROR` | regression, large errors must weigh more | columns of `y_true` | `mean((y_pred - y_true)²)` | `dinputs = 2 · (y_pred - y_true) / size` |
| `LOSS_MEAN_ABSOLUTE_ERROR` | regression, target has outliers | columns of `y_true` | `mean(abs(y_pred - y_true))` | `dinputs = sign(y_pred - y_true) / size` |

`LOSS_CATEGORICAL_CROSSENTROPY` reads `y_true` as integer class indices.

### `optimizers.h` / `optimizers.c`

`optimizer_step` changes the parameters **in place**. `parameters` is the array of pointers to every `weights` and `biases`, `gradients` the array of pointers to every `dweights` and `dbiases`, in the same order (`num_parameters = num_layers * 2`). In formulas: `p` is parameter, `g` its gradient, `lr` current learning rate, `m` is `momentums`, `c` is `caches`, `t` is `iterations` (already incremented).

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Optimizer` | `optimizer_sgd_create` | `learning_rate`, `momentum`, `decay` | – | creates SGD optimizer |
| | `optimizer_adam_create` | `learning_rate`, `epsilon`, `beta_1`, `beta_2`, `decay` | – | creates Adam optimizer |
| | `optimizer_build` | `opt`, `parameters`, `num_parameters` | `iterations`, `momentums`, `caches` | `iterations = 0`; allocates zero tensors for `momentums` (and `caches` for Adam) |
| | `optimizer_step` | `opt`, `parameters`, `gradients`, `num_parameters` | `lr`, `iterations` | `lr = learning_rate / (1 + decay · iterations)`; `iterations += 1`; updates `p` in place |
| | `optimizer_summary` | `opt` | – | prints optimizer parameters |
| | `optimizer_free` | `opt` | – | frees momentum and cache tensors |

| Optimizer | Formula for each parameter `p`, gradient `g`, momentum `m`, cache `c` |
|---|---|
| SGD | `m = momentum · m + lr · g`; `p -= m` |
| Adam | `m = β₁ · m + (1 - β₁) · g`; `c = β₂ · c + (1 - β₂) · g²`; $\hat{m} = m / (1 - \beta_1^t)$; $\hat{c} = c / (1 - \beta_2^t)$; $p \mathrel{-}= \text{lr} \cdot \hat{m} / (\sqrt{\hat{c}} + \varepsilon)$ |

| Argument | Default / Common | How to set it |
|---|---|---|
| `learning_rate` | – | Adam: `0.001` to `0.01`; SGD: `0.01` to `0.1`; lower it if loss oscillates |
| `momentum` | `0.0` | `0.9`, in `[0, 1)` |
| `decay` | `0.0` | learning rate halves after `1 / decay` iterations: `1e-3` is a start, about `1 / epochs` |
| `epsilon`, `beta_1`, `beta_2` | `1e-7`, `0.9`, `0.999` | standard Adam defaults (`beta_1`, `beta_2` in `[0, 1)`) |

### `accuracies.h` / `accuracies.c`

`accuracy_forward` returns the fraction of correct outputs. It is a report: it never affects training. Every accuracy has a `tolerance`, the error it accepts, which `Model` prints: it is `0.0` for categorical and binary, and computed by `accuracy_forward` for regression (`fraction · std(y_true)`).

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Accuracy` | `accuracy_categorical_create` | `void` | – | `mean(argmax(y_pred) == y_true)` |
| | `accuracy_binary_create` | `void` | – | `mean((y_pred > 0.5) == y_true)` |
| | `accuracy_regression_create` | `fraction` | – | `tolerance = fraction · std(y_true)`; `mean(abs(y_pred - y_true) < tolerance)` |
| | `accuracy_forward` | `acc`, `y_pred`, `y_true` | `tolerance` | computes metric over samples |
| | `accuracy_summary` | `acc` | – | prints accuracy name / fraction |
| | `accuracy_free` | `acc` | – | frees accuracy struct |

| Argument | Default | How to set it |
|---|---|---|
| `fraction` | `0.1` | output is correct when within `fraction` standard deviations of target: `0.1` strict, `0.5` loose |

### `model.h` / `model.c`

| Struct | Function | Arguments | Derived | What it does |
|---|---|---|---|---|
| `Model` | `model_create` | `layers`, `num_layers`, `loss`, `optimizer`, `accuracy` | – | stores pointers to components |
| | `model_forward` | `m`, `X`, `training` | – | feeds `X` through layers in order; returns last layer output (`y_pred`). `fit` uses `training=1`; use `0` to predict |
| | `model_fit` | `m`, `X`, `y`, `epochs`, `prints` | `out_features`, `in_features`, weights and optimizer state | builds network, then trains (see below) |
| | `model_evaluate` | `m`, `X`, `y`, `out_loss`, `out_accuracy` | – | runs `forward(m, X, 0)`, prints and optionally stores `(loss, accuracy)` |
| | `model_summary` | `m` | – | prints summaries of layers, loss, optimizer, accuracy, per-layer dimensions and total parameters |
| | `model_free` | `m` | – | frees layers, loss, optimizer, accuracy and model struct |

`model_fit`:
1. `out_features` of the last layer = `loss_out_features(m->loss, y)`.
2. `layer_dense_build` every layer in order (`in_features = X->cols`, then previous `out_features`), then `optimizer_build(m->optimizer, parameters, num_params)`.
3. `model_summary(m)`, then prints `fit epochs=...`.
4. For each epoch, on the whole dataset:
   1. `model_forward(m, X, 1)`
   2. `loss_backward(m->loss, y_pred, y)`, then every layer's `layer_dense_backward` in reverse order, each `dinputs` becoming the previous layer's `dvalues`
   3. `optimizer_step(m->optimizer, parameters, gradients, num_params)`
   4. on `prints` epochs spread over the run: prints `loss`, `accuracy`, `tolerance` of this `y_pred`

| Argument | Default | How to set it |
|---|---|---|
| `epochs` | required | raise it until the `fit` loss stops decreasing |
| `prints` | `100` | number of progress rows across the run; `0` prints none |
| `training` | `0` | `1` during `model_fit`, `0` for evaluation / inference |

### `random.h` / `random.c`

The library's own random generator, a 64-bit linear congruential generator (`state = a · state + c` mod 2⁶⁴, Knuth's MMIX constants). The initial seed is `42`, so a program that never calls `set_seed` is still reproducible.

| Function | Arguments | Derived | What it does |
|---|---|---|---|
| `set_rng_seed` | `seed` | – | sets the generator state |
| `rng_uniform` | `void` | – | advances the state and returns a number in $[0, 1)$ from its top 53 bits (the low bits of an LCG are weak) |

### `utils.h` / `utils.c`

| Function | Arguments | Derived | What it does |
|---|---|---|---|
| `set_seed` | `seed` | – | calls `set_rng_seed`: same seed gives same initial weights and dropout masks on every platform; prints `seed` |
| `load_dataset` | `name`, `&X_train`, `&y_train`, `&X_test`, `&y_test` | `X_train`, `y_train`, `X_test`, `y_test` | reads `datasets/{name}_train.csv` and `datasets/{name}_test.csv`; `y` is last column $(N, 1)$, `X` the others; prints `name`, `train`, `test`, `features` |
| `normalize` | `X_train`, `X_test` | mean and std per feature | `(X - mean) / std` for both, using mean and std of `X_train` (`std = 0` becomes `1.0`); prints mean and std before/after |

---

## Fixed constants

They are part of the formulas, not of the configuration: `1e-7` (clip of cross-entropies), `0.5` (threshold of `Accuracy_Binary`), `±500` (clip of `Activation_Sigmoid`), `√(2 / (in_features + out_features))` (initial weights scale).

---

<p align="center">
  &copy; Antonio Pelusi
</p>
