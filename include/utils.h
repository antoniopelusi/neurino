#ifndef UTILS_H
#define UTILS_H

#include "tensor.h"

void set_seed(int seed);
void load_dataset(const char* name, Tensor** X_train, Tensor** y_train, Tensor** X_test, Tensor** y_test);
void normalize(Tensor* X_train, Tensor* X_test);

#endif // UTILS_H
