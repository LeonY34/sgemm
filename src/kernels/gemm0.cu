#include "gemm_kernels.cuh"

#include <cublas_v2.h>
#include <stdexcept>

static void cublasCheck(cublasStatus_t status, const char *msg)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error(msg);
    }
}

// cuBLAS SGEMM baseline for performance comparison.
// Assumes row-major inputs A (M x K), B (K x N), C (M x N).
// We call column-major GEMM computing C^T = (A B)^T by swapping A/B and dimensions.
void launch_gemm_0(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    cublasHandle_t handle{};
    cublasCheck(cublasCreate(&handle), "cublasCreate failed");
    cublasCheck(cublasSetStream(handle, stream), "cublasSetStream failed");

    const float alpha = p.alpha;
    const float beta = p.beta;

    // Column-major call: C_col (N x M) = alpha * B_col (N x K) * A_col (K x M) + beta * C_col
    // where B_col = B_row^T, A_col = A_row^T, C_col = C_row^T. This yields C_row = alpha*A_row*B_row + beta*C_row.
    cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        static_cast<int>(p.N), // m
        static_cast<int>(p.M), // n
        static_cast<int>(p.K), // k
        &alpha,
        B, static_cast<int>(p.N), // A matrix in column-major (B_row^T)
        A, static_cast<int>(p.K), // B matrix in column-major (A_row^T)
        &beta,
        C, static_cast<int>(p.N)); // C in column-major (C_row^T)

    cublasCheck(st, "cublasSgemm failed");
    cublasDestroy(handle);
}
