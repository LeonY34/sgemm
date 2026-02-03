#include "gemm_kernels.cuh"

__global__ void gemm_1(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N)
    {
        float temp = 0.0f;
        for (uint i = 0; i < K; ++i)
        {
            temp += A[K * x + i] * B[N * i + y];
        }
        C[N * x + y] = alpha * temp + beta * C[N * x + y];
    }
}

void launch_gemm_1(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BlockX, BlockY
    dim3 block(BlockX, BlockY); // was MM, MN
    dim3 grid(CEIL_DIV(p.M, block.x), CEIL_DIV(p.N, block.y)); // was (p.M + block.x - 1) / block.x, (p.N + block.y - 1) / block.y
    // 每个thread计算C中的一个值
    gemm_1<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
