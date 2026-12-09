from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='naive-cu-extensions',
    ext_modules=[
        CUDAExtension(
            name='custom_inference_extension',
            sources=[
                'csrc/inference/binding.cpp',
                'csrc/inference/kernels/matmul_fwd.cu',
                'csrc/inference/kernels/gemv_fwd.cu',
                # ... other kernel files
            ],
            extra_compile_args={'nvcc': ['-O3']}
        )
    ],
    cmdclass={'build_ext': BuildExtension}
)