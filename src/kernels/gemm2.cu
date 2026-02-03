#include "gemm_kernels.cuh"

__global__ void gemm_2(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint y = blockIdx.x * blockDim.x + threadIdx.x;
    const uint x = blockIdx.y * blockDim.y + threadIdx.y;
    // 行列交换确保coleasce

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

void launch_gemm_2(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BlockX, BlockY
    dim3 block(BlockY, BlockX); // was BLSIZE, BLSIZE
    dim3 grid(CEIL_DIV(p.N, block.y), CEIL_DIV(p.M, block.x)); // was (p.N + block.x - 1) / block.x, (p.M + block.y - 1) / block.y
    // 交换行列顺序
    gemm_2<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
