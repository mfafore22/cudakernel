#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define INPUT_SIZE 784
#define HIDDEN_SIZE 256
#define OUTPUT_SIZE 10
#define BATCH_SIZE 8
#define EPOCHS 10
#define LEARNING_RATE 0.01f
#define TRAIN_SIZE 10000
#define TEST_SIZE 10000

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            cudaDeviceReset(); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, \
                    (int)status); \
            cudaDeviceReset(); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// All d_* are device pointers. Matrices are row-major.
typedef struct {
    cublasHandle_t cublas_handle;
    float *d_weights1, *d_weights2, *d_bias1, *d_bias2;   // [IN x HID], [HID x OUT], [HID], [OUT]
    float *d_grad_weights1, *d_grad_weights2;             // same shapes as weights
    float *d_grad_bias1, *d_grad_bias2;                   // same shapes as biases
    float *d_input_batch;                                 // [BATCH x INPUT_SIZE]
    float *d_fc1_output;                                  // [BATCH x HIDDEN_SIZE] (after ReLU)
    float *d_fc2_output;                                  // [BATCH x OUTPUT_SIZE] (logits)
    float *d_grad_output;                                 // [BATCH x OUTPUT_SIZE] dLoss/dlogits
    float *d_grad_hidden;                                 // [BATCH x HIDDEN_SIZE] dLoss/dhidden
    int *d_labels;                                        // [BATCH] class index per sample
    float *d_loss;                                        // [1] running sum of cross-entropy loss
} NeuralNetworkCUDA;

// Host-side init helpers (same as neural.c) — fill on CPU, then copy to GPU
void initialize_weights(float *weights, int input_size, int output_size) {
    float scale = sqrtf(6.0f / input_size);
    for (int i = 0; i < input_size * output_size; i++) {
        weights[i] = ((float)rand() / RAND_MAX) * 2.0f * scale - scale;
    }
}

void initialize_bias(float *bias, int size) {
    for (int i = 0; i < size; i++) {
        bias[i] = 0.0f;
    }
}

// Declared here because initialize_neural_network calls it before its definition
void initialize_random_weights(NeuralNetworkCUDA *nn);

void initialize_neural_network(NeuralNetworkCUDA *nn) {
    CUBLAS_CHECK(cublasCreate(&nn->cublas_handle));

    CUDA_CHECK(cudaMalloc(&nn->d_weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_bias2, OUTPUT_SIZE * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&nn->d_grad_weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_bias2, OUTPUT_SIZE * sizeof(float)));

    // Activation buffers sized for the largest batch we will run
    CUDA_CHECK(cudaMalloc(&nn->d_input_batch, BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_fc1_output, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_fc2_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_hidden, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_labels, BATCH_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&nn->d_loss, sizeof(float)));

    initialize_random_weights(nn);
}

void initialize_random_weights(NeuralNetworkCUDA *nn) {
    float *h_weights1 = (float *)malloc(INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    initialize_weights(h_weights1, INPUT_SIZE, HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->d_weights1, h_weights1,
        INPUT_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_weights1);

    float *h_weights2 = (float *)malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    initialize_weights(h_weights2, HIDDEN_SIZE, OUTPUT_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->d_weights2, h_weights2,
        HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_weights2);

    float *h_bias1 = (float *)malloc(HIDDEN_SIZE * sizeof(float));
    initialize_bias(h_bias1, HIDDEN_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->d_bias1, h_bias1,
        HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_bias1);

    float *h_bias2 = (float *)malloc(OUTPUT_SIZE * sizeof(float));
    initialize_bias(h_bias2, OUTPUT_SIZE);
    CUDA_CHECK(cudaMemcpy(nn->d_bias2, h_bias2,
        OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    free(h_bias2);
}

void free_neural_network(NeuralNetworkCUDA *nn) {
    CUDA_CHECK(cudaFree(nn->d_weights1));
    CUDA_CHECK(cudaFree(nn->d_weights2));
    CUDA_CHECK(cudaFree(nn->d_bias1));
    CUDA_CHECK(cudaFree(nn->d_bias2));
    CUDA_CHECK(cudaFree(nn->d_grad_weights1));
    CUDA_CHECK(cudaFree(nn->d_grad_weights2));
    CUDA_CHECK(cudaFree(nn->d_grad_bias1));
    CUDA_CHECK(cudaFree(nn->d_grad_bias2));
    CUDA_CHECK(cudaFree(nn->d_input_batch));
    CUDA_CHECK(cudaFree(nn->d_fc1_output));
    CUDA_CHECK(cudaFree(nn->d_fc2_output));
    CUDA_CHECK(cudaFree(nn->d_grad_output));
    CUDA_CHECK(cudaFree(nn->d_grad_hidden));
    CUDA_CHECK(cudaFree(nn->d_labels));
    CUDA_CHECK(cudaFree(nn->d_loss));
    CUBLAS_CHECK(cublasDestroy(nn->cublas_handle));
}

__global__ void relu_forward_kernel(float *x, int size) { //
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        x[idx] = fmaxf(0.0f, x[idx]);
    }
}

__global__ void bias_forward_kernel(float *x, float *bias, int batch_size,
int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / size; //
    int i = idx % size;

    if (b < batch_size && i < size) {
        x[idx] += bias[i];
    }
}

// grad[i] *= (x[i] > 0). x is the ReLU output; post-ReLU > 0 exactly when
// pre-ReLU > 0, so the mask is the same.
__global__ void relu_backward_kernel(float *grad, float *x, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad[idx] *= (x[idx] > 0.0f) ? 1.0f : 0.0f;
    }
}

// grad_bias[i] = sum over batch of grad[b][i].
// One thread per element of grad, so threads in different rows add into the
// same grad_bias[i] -> atomicAdd. grad_bias must be zeroed first (your
// cudaMemset in backward_pass_only does that).
__global__ void bias_backward_kernel(float *grad, float *grad_bias,
int batch_size, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * size) {
        int i = idx % size;
        atomicAdd(&grad_bias[i], grad[idx]);
    }
}

__global__ void softmax_kernel(float *x, int batch_size, int size) {
    // One block per sample, and only thread 0 does the work.
    // Without the threadIdx guard, a launch with >1 thread would race on x.
    int b = blockIdx.x;
    if (b < batch_size && threadIdx.x == 0) {
        float max_val = x[b * size];
        for (int i = 1; i < size; ++i) {
            max_val = fmaxf(max_val, x[b * size + i]); //
        }

        float sum = 0.0f;
        for (int i = 0; i < size; ++i) {
            x[b * size + i] = expf(x[b * size + i] - max_val);
            sum += x[b * size + i];
        }

        for (int i = 0; i < size; ++i) {
            x[b * size + i] = fmaxf(x[b * size + i] / sum, 1e-7f); //
        }
    }
}

// Fused softmax + cross-entropy, one thread per sample.
//   grad[b][i] = (softmax(logits[b])[i] - (i == labels[b])) / batch_size
//   *loss     += -log softmax(logits[b])[labels[b]]
// The loss uses log-softmax directly (logit - max - log(sum)) so it never
// takes log of a tiny probability. *loss must be zeroed before the first launch.
__global__ void softmax_cross_entropy_kernel(const float *logits,
const int *labels, float *grad, float *loss, int batch_size, int size) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;

    const float *row = logits + b * size;
    float *g = grad + b * size;

    float max_val = row[0];
    for (int i = 1; i < size; ++i) {
        max_val = fmaxf(max_val, row[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        g[i] = expf(row[i] - max_val);   // stash exp values in grad
        sum += g[i];
    }

    int y = labels[b];
    for (int i = 0; i < size; ++i) {
        float p = g[i] / sum;
        g[i] = (p - (i == y ? 1.0f : 0.0f)) / batch_size;
    }

    atomicAdd(loss, -(row[y] - max_val - logf(sum)));
}

void forward_pass_only(NeuralNetworkCUDA *nn, int batch_size) {
        const float alpha = 1.0f, beta = 0.0f;

        CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               HIDDEN_SIZE, batch_size, INPUT_SIZE,
                               &alpha, nn->d_weights1, HIDDEN_SIZE,
                               nn->d_input_batch, INPUT_SIZE, &beta,
                               nn->d_fc1_output,
                               HIDDEN_SIZE));

        int total_hidden = batch_size * HIDDEN_SIZE;
        int grid_hidden = (total_hidden + 255) / 256;
        bias_forward_kernel<<<grid_hidden, 256>>>(nn->d_fc1_output, nn->d_bias1,
        batch_size, HIDDEN_SIZE);

        relu_forward_kernel<<<grid_hidden, 256>>>(
            nn->d_fc1_output, total_hidden);

        CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               OUTPUT_SIZE, batch_size, HIDDEN_SIZE,
                               &alpha, nn->d_weights2, OUTPUT_SIZE,
                               nn->d_fc1_output, HIDDEN_SIZE, &beta,
                               nn->d_fc2_output,
                               OUTPUT_SIZE));

        int total_out = batch_size * OUTPUT_SIZE;
        int grid_out = (total_out + 255) / 256;
        bias_forward_kernel<<<grid_out, 256>>>(nn->d_fc2_output, nn->d_bias2,
        batch_size, OUTPUT_SIZE);
        CUDA_CHECK(cudaDeviceSynchronize());
}


void backward_pass_only(NeuralNetworkCUDA *nn, int batch_size) {
    const float alpha = 1.0f, beta = 0.0f;

    CUDA_CHECK(cudaMemset(nn->d_grad_weights1, 0, INPUT_SIZE *
    HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMemset(nn->d_grad_weights2, 0, HIDDEN_SIZE *
    OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMemset(nn->d_grad_bias1, 0, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMemset(nn->d_grad_bias2, 0, OUTPUT_SIZE * sizeof(float)));

    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                           OUTPUT_SIZE, HIDDEN_SIZE, batch_size,
                           &alpha, nn->d_grad_output, OUTPUT_SIZE,
                           nn->d_fc1_output, HIDDEN_SIZE, &beta,
                           nn->d_grad_weights2,
                           OUTPUT_SIZE));

    int total_out = batch_size * OUTPUT_SIZE;
    int grid_out = (total_out + 255) / 256;
    bias_backward_kernel<<<grid_out, 256>>>(nn->d_grad_output,
    nn->d_grad_bias2, batch_size, OUTPUT_SIZE);

    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                           HIDDEN_SIZE, batch_size, OUTPUT_SIZE,
                           &alpha, nn->d_weights2, OUTPUT_SIZE,
                           nn->d_grad_output, OUTPUT_SIZE, &beta,
                           nn->d_grad_hidden,
                           HIDDEN_SIZE));

    int total_hidden = batch_size * HIDDEN_SIZE;
    int grid_hidden = (total_hidden + 255) / 256;
    relu_backward_kernel<<<grid_hidden, 256>>>(nn->d_grad_hidden,
    nn->d_fc1_output, total_hidden);

    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T,
                           HIDDEN_SIZE, INPUT_SIZE, batch_size,
                           &alpha, nn->d_grad_hidden, HIDDEN_SIZE,
                           nn->d_input_batch, INPUT_SIZE, &beta,
                           nn->d_grad_weights1,
                           HIDDEN_SIZE));

    bias_backward_kernel<<<grid_hidden, 256>>>(nn->d_grad_hidden,
    nn->d_grad_bias1, batch_size, HIDDEN_SIZE);
}


// SGD update: param = param - lr * grad, via cublasSaxpy (y = alpha*x + y)
void update_weights_only(NeuralNetworkCUDA *nn, float lr) {
    float neg_lr = -lr;

    CUBLAS_CHECK(cublasSaxpy(nn->cublas_handle, INPUT_SIZE * HIDDEN_SIZE,
                           &neg_lr, nn->d_grad_weights1, 1,
                           nn->d_weights1, 1));
    CUBLAS_CHECK(cublasSaxpy(nn->cublas_handle, HIDDEN_SIZE * OUTPUT_SIZE,
                           &neg_lr, nn->d_grad_weights2, 1,
                           nn->d_weights2, 1));
    CUBLAS_CHECK(cublasSaxpy(nn->cublas_handle, HIDDEN_SIZE,
                           &neg_lr, nn->d_grad_bias1, 1,
                           nn->d_bias1, 1));
    CUBLAS_CHECK(cublasSaxpy(nn->cublas_handle, OUTPUT_SIZE,
                           &neg_lr, nn->d_grad_bias2, 1,
                           nn->d_bias2, 1));

    CUDA_CHECK(cudaDeviceSynchronize());
}


// Fills d_grad_output from the current logits and adds the batch loss into
// d_loss. Labels for the batch must already be in d_labels.
void compute_loss_and_grad(NeuralNetworkCUDA *nn, int batch_size) {
    int threads = 32;
    int blocks = (batch_size + threads - 1) / threads;
    softmax_cross_entropy_kernel<<<blocks, threads>>>(nn->d_fc2_output,
        nn->d_labels, nn->d_grad_output, nn->d_loss, batch_size, OUTPUT_SIZE);
    CUDA_CHECK(cudaGetLastError());
}


// Reads `count` rows of `row_size` elements from a raw binary file.
void load_binary(const char *path, void *dst, size_t elem_size,
size_t count) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Could not open %s\n", path);
        exit(EXIT_FAILURE);
    }
    size_t got = fread(dst, elem_size, count, f);
    fclose(f);
    if (got != count) {
        fprintf(stderr, "%s: expected %zu elements, read %zu\n",
                path, count, got);
        exit(EXIT_FAILURE);
    }
}

// Same normalization as pytorchsetup.py
void normalize(float *x, size_t n) {
    const float mean = 0.1307f, std = 0.3081f;
    for (size_t i = 0; i < n; i++) {
        x[i] = (x[i] - mean) / std;
    }
}


// Runs the test set through the network and returns accuracy in [0, 1].
float evaluate(NeuralNetworkCUDA *nn, const float *X, const int *y, int n) {
    float h_logits[BATCH_SIZE * OUTPUT_SIZE];
    int correct = 0;

    for (int start = 0; start < n; start += BATCH_SIZE) {
        int bs = (n - start < BATCH_SIZE) ? (n - start) : BATCH_SIZE;

        CUDA_CHECK(cudaMemcpy(nn->d_input_batch, X + (size_t)start * INPUT_SIZE,
            bs * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
        forward_pass_only(nn, bs);
        CUDA_CHECK(cudaMemcpy(h_logits, nn->d_fc2_output,
            bs * OUTPUT_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

        for (int b = 0; b < bs; b++) {
            int pred = 0;
            for (int i = 1; i < OUTPUT_SIZE; i++) {
                if (h_logits[b * OUTPUT_SIZE + i] >
                    h_logits[b * OUTPUT_SIZE + pred]) {
                    pred = i;
                }
            }
            if (pred == y[start + b]) correct++;
        }
    }
    return (float)correct / n;
}


int main(void) {
    srand(42);

    float *X_train = (float *)malloc((size_t)TRAIN_SIZE * INPUT_SIZE * sizeof(float));
    int   *y_train = (int *)malloc(TRAIN_SIZE * sizeof(int));
    float *X_test  = (float *)malloc((size_t)TEST_SIZE * INPUT_SIZE * sizeof(float));
    int   *y_test  = (int *)malloc(TEST_SIZE * sizeof(int));

    // Files hold 60000 train / 10000 test rows; we read only the first N.
    load_binary("data/X_train.bin", X_train, sizeof(float), (size_t)TRAIN_SIZE * INPUT_SIZE);
    load_binary("data/y_train.bin", y_train, sizeof(int), TRAIN_SIZE);
    load_binary("data/X_test.bin",  X_test,  sizeof(float), (size_t)TEST_SIZE * INPUT_SIZE);
    load_binary("data/y_test.bin",  y_test,  sizeof(int), TEST_SIZE);
    normalize(X_train, (size_t)TRAIN_SIZE * INPUT_SIZE);
    normalize(X_test,  (size_t)TEST_SIZE * INPUT_SIZE);

    NeuralNetworkCUDA nn;
    initialize_neural_network(&nn);

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        CUDA_CHECK(cudaMemset(nn.d_loss, 0, sizeof(float)));
        CUDA_CHECK(cudaEventRecord(t0));

        for (int start = 0; start < TRAIN_SIZE; start += BATCH_SIZE) {
            int bs = (TRAIN_SIZE - start < BATCH_SIZE) ? (TRAIN_SIZE - start)
                                                       : BATCH_SIZE;

            CUDA_CHECK(cudaMemcpy(nn.d_input_batch,
                X_train + (size_t)start * INPUT_SIZE,
                bs * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(nn.d_labels, y_train + start,
                bs * sizeof(int), cudaMemcpyHostToDevice));

            forward_pass_only(&nn, bs);
            compute_loss_and_grad(&nn, bs);
            backward_pass_only(&nn, bs);
            update_weights_only(&nn, LEARNING_RATE);
        }

        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

        float h_loss = 0.0f;
        CUDA_CHECK(cudaMemcpy(&h_loss, nn.d_loss, sizeof(float),
                              cudaMemcpyDeviceToHost));
        float acc = evaluate(&nn, X_test, y_test, TEST_SIZE);

        printf("Epoch %2d  loss %.4f  test acc %.2f%%  (%.0f ms)\n",
               epoch + 1, h_loss / TRAIN_SIZE, acc * 100.0f, ms);
    }

    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    free_neural_network(&nn);
    free(X_train); free(y_train); free(X_test); free(y_test);
    return 0;
}
