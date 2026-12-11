#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

// Naive matmul, C = A * B, same as 1_kernels/gemm.cu.
// A is M x K, B is K x N, C is M x N, all row-major.
__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int M_rows, int N_cols, int K_shared_dim) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M_rows && column < N_cols) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K_shared_dim; ++k_idx) {
            sum += A[row * K_shared_dim + k_idx] * B[k_idx * N_cols + column];
        }
        C[row * N_cols + column] = sum;
    }
}

torch::Tensor matmul_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.scalar_type() == torch::kFloat32 &&
                B.scalar_type() == torch::kFloat32,
                "A and B must be float32");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0),
                "shape mismatch: A is ", A.sizes(), ", B is ", B.sizes());

    // The kernel indexes row-major memory directly, so transposed or
    // sliced views must be made contiguous first.
    A = A.contiguous();
    B = B.contiguous();

    c10::cuda::CUDAGuard device_guard(A.device());

    const int M = A.size(0);
    const int K = A.size(1);
    const int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    matmul_kernel<<<grid, block, 0, stream>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return C;
}
