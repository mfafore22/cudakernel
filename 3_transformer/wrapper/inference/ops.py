import custom_inference_extension as ext


def matmul(A, B):
    # matmul_forward checks the inputs and makes them contiguous itself.
    return ext.matmul_forward(A, B)
