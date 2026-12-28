#pragma once
#include "common-context.cuh"

void ggml_cuda_op_mul_mat_certleech(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_certleech_glu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * gate_w,
    const ggml_tensor * up_w,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * glu_dst
);
