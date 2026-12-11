import custom_inference_extension as ext

def matmul(A, B):
    A = A.contiguous()
    B = B.contiguous()
    return ext.matmul_forward(A, B)