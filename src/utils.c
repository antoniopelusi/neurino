#include "utils.h"

#include <stdio.h>
#include <stdlib.h>

#include "random.h"

/*
 * Sets the seed of the random generator and prints it.
 *
 * The same seed gives the same initial weights and dropout masks, so a run can be repeated exactly.
 */
void set_seed(int seed) {
    set_rng_seed((unsigned long long)seed);
    printf("%-30sseed=%d\n", "set_seed", seed);
}

/*
 * Reads a CSV file of numbers into a tensor, skipping the first row (the header).
 *
 * Reads the whole file in memory, counts the columns on the first data row and the rows on the newlines,
 * then converts every number with strtod, ignoring commas and spaces.
 */
static Tensor* read_csv_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Error opening file: %s\n", path);
        exit(EXIT_FAILURE);
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    char* buffer = (char*)xmalloc(fsize + 1);
    size_t read_bytes = fread(buffer, 1, fsize, f);
    buffer[read_bytes] = '\0';
    fclose(f);

    char* p = buffer;
    while (*p && *p != '\n') p++;
    if (*p == '\n') p++;

    char* scan = p;
    int num_cols = 0;
    while (*scan && *scan != '\n' && *scan != '\r') {
        if (*scan == ',') num_cols++;
        scan++;
    }
    if (scan > p) num_cols++;

    int num_rows = 0;
    while (*scan) {
        if (*scan == '\n') num_rows++;
        scan++;
    }
    if (scan > p && *(scan - 1) != '\n') num_rows++;

    Tensor* t = tensor_create(num_rows, num_cols);
    double* data = t->data;
    int idx = 0;

    char* endp;
    while (*p && idx < t->size) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;
        if (!*p) break;
        data[idx++] = strtod(p, &endp);
        p = endp;
    }

    t->rows = idx / num_cols;
    t->size = t->rows * num_cols;
    free(buffer);
    return t;
}

/*
 * Loads datasets/{name}_train.csv and datasets/{name}_test.csv and splits each into features X and target y.
 *
 * The last column is the target y, all the others are the features X. The sizes are printed.
 */
void load_dataset(const char* name, Tensor** X_train, Tensor** y_train, Tensor** X_test, Tensor** y_test) {
    char train_path[256];
    char test_path[256];
    snprintf(train_path, sizeof(train_path), "datasets/%s_train.csv", name);
    snprintf(test_path, sizeof(test_path), "datasets/%s_test.csv", name);

    Tensor* train_raw = read_csv_file(train_path);
    Tensor* test_raw = read_csv_file(test_path);

    int num_features = train_raw->cols - 1;

    *X_train = tensor_slice_columns(train_raw, 0, num_features);
    *y_train = tensor_slice_columns(train_raw, num_features, train_raw->cols);

    *X_test = tensor_slice_columns(test_raw, 0, num_features);
    *y_test = tensor_slice_columns(test_raw, num_features, test_raw->cols);

    printf("%-30sname=%s train=%d test=%d features=%d\n", "load_dataset", name, (*X_train)->rows, (*X_test)->rows, num_features);

    tensor_free(train_raw);
    tensor_free(test_raw);
}

/*
 * Standardizes the features in place: every train column ends with mean 0 and standard deviation 1.
 *
 * x = (x - mean) / std for each column, with mean and std computed on the train set only and applied to both,
 * because the test set stands for new data that must not influence the preparation. A column with std 0 is divided by 1.
 * Mean and std of the whole train set, before and after, are printed.
 */
void normalize(Tensor* X_train, Tensor* X_test) {
    double mean_before = tensor_mean(X_train);
    double std_before = tensor_std(X_train);

    Tensor* mean_vec = tensor_mean_axis0(X_train);
    Tensor* std_vec = tensor_std_axis0(X_train);

    for (int j = 0; j < std_vec->cols; ++j) {
        if (std_vec->data[j] == 0.0) {
            std_vec->data[j] = 1.0;
        }
    }

    int m_train = X_train->rows;
    int n_train = X_train->cols;
    double* train_data = X_train->data;
    for (int i = 0; i < m_train; ++i) {
        int i_n = i * n_train;
        for (int j = 0; j < n_train; ++j) {
            train_data[i_n + j] = (train_data[i_n + j] - mean_vec->data[j]) / std_vec->data[j];
        }
    }

    int m_test = X_test->rows;
    int n_test = X_test->cols;
    double* test_data = X_test->data;
    for (int i = 0; i < m_test; ++i) {
        int i_n = i * n_test;
        for (int j = 0; j < n_test; ++j) {
            test_data[i_n + j] = (test_data[i_n + j] - mean_vec->data[j]) / std_vec->data[j];
        }
    }

    double mean_after = tensor_mean(X_train);
    double std_after = tensor_std(X_train);

    printf("%-30sbefore: mean=%.4f std=%.4f after: mean=%.4f std=%.4f\n", "normalize", mean_before, std_before, mean_after, std_after);

    tensor_free(mean_vec);
    tensor_free(std_vec);
}
