#include <torch/extension.h>

torch::Tensor matmul_forward(torch::Tensor A, torch::Tensor B);
torch::Tensor gemv_forward(torch::Tensor A, torch::Tensor x);
torch::Tensor layernorm_forward(torch::Tensor x, torch::Tensor w,
 torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("matmul_forward", &matmul_forward, "Matrix multiplication");
    m.def("gemv_forward", &gemv_forward, "Matrix-vector multiplication");
    m.def("layernorm_forward", &layernorm_forward, "Layer normalization");
}
