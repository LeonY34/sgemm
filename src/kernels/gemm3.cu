#include "gemm_kernels.cuh"

__global__ void gemm_3(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint TILE = BlockX; // was BLSIZE
    const uint threadRow = threadIdx.y;
    const uint threadCol = threadIdx.x;
    const uint blockRow = blockIdx.y;
    const uint blockCol = blockIdx.x;
    const uint x = blockRow * TILE + threadRow;
    const uint y = blockCol * TILE + threadCol;

    __shared__ float As[TILE * TILE];
    __shared__ float Bs[TILE * TILE];

    A += blockRow * TILE * K;
    B += blockCol * TILE;

    float temp = 0.0f;

    for (uint bl = 0; bl < K; bl += TILE)
    {
        As[threadRow * TILE + threadCol] = A[threadRow * K + threadCol];
        Bs[threadRow * TILE + threadCol] = B[threadRow * N + threadCol];
        __syncthreads();

        for (uint i = 0; i < TILE; ++i)
        {
            temp += As[threadRow * TILE + i] * Bs[i * TILE + threadCol];
        }
        __syncthreads();

        A += TILE;
        B += TILE * N;
    }
    C[x * N + y] = alpha * temp + beta * C[x * N + y];
}

void launch_gemm_3(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BlockX, BlockY
    // 切成正方形，否则A和B获取的数不同，不好对齐。
    // 每次把一个正方形读入SMEM，然后再操作。
    assert(BlockX == BlockY);
    assert(p.K % BlockX == 0);
    dim3 block(BlockX, BlockY); // was BLSIZE, BLSIZE
    dim3 grid(CEIL_DIV(p.N, block.x), CEIL_DIV(p.M, block.y)); // was (p.N + block.x - 1) / block.x, (p.M + block.y - 1) / block.y
    // 交换行列顺序
    gemm_3<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
