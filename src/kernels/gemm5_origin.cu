#include "gemm_kernels.cuh"

__global__ void gemm_5_origin(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    assert(TM == BM / BK);
    assert(TN == BN / BK);
    const uint threadRow = threadIdx.x / BK;
    const uint threadCol = threadIdx.x % BK;
    const uint threadPos = threadIdx.x;

    A += (blockIdx.x * BM) * K;
    B += blockIdx.y * BN;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    float regM[TM];
    float regN[TN];

    float threadRes[TM * TN] = {0.0f};

    for (uint bl = 0; bl < K; bl += BK)
    {
        for (uint i = 0; i < TM; ++i)
        {
            As[(threadRow + i * BK) * BK + threadCol] = A[(threadRow + i * BK) * K + threadCol];
        }
        for (uint i = 0; i < TN; ++i)
        {
            Bs[i * BN + threadPos] = B[i * N + threadPos];
        }

        __syncthreads();

        for (uint t = 0; t < BK; ++t)
        {
            for (uint i = 0; i < TM; ++i)
            {
                regM[i] = As[(threadRow + i * BK) * BK + t];
            }
            for (uint i = 0; i < TN; ++i)
            {
                regN[i] = Bs[t * BN + threadCol + i * BK];
            }

            for (uint i = 0; i < TM; ++i)
            {
                for (uint j = 0; j < TN; ++j)
                {
                    threadRes[i * TN + j] += regM[i] * regN[j];
                }
            }
        }
        A += BK;
        B += BK * N;
        __syncthreads();
    }

    for (uint i = 0; i < TM; ++i)
    {
        for (uint j = 0; j < TN; ++j)
        {
            const uint idx = (blockIdx.x * BM + threadRow + i * BK) * N + (blockIdx.y * BN + threadCol + j * BK);
            C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
        }
    }
}

void launch_gemm_5_origin(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // 只有BM=BN=64,BK=8时有效
    dim3 block(BK * BK);
    dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BN)); // was (p.M + BM - 1) / BM, (p.N + BN - 1) / BN
    gemm_5_origin<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
