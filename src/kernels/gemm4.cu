#include "gemm_kernels.cuh"

__global__ void gemm_4(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint threadRowA = threadIdx.x / BK;
    const uint threadColA = threadIdx.x % BK;
    const uint threadRowB = threadIdx.x / BM;
    const uint threadColB = threadIdx.x % BM;
    const uint blockRowA = blockIdx.x;
    const uint blockColA = blockIdx.y;
    const uint TILE = BM / BK;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BM];

    A += blockRowA * BM * K;
    B += blockColA * BM;

    float threadRes[TILE] = {0.0f};

    for (uint bl = 0; bl < K; bl += BK)
    {
        As[threadIdx.x] = A[threadRowA * K + threadColA];
        Bs[threadIdx.x] = B[threadRowB * N + threadColB];
        __syncthreads();

        for (uint i = 0; i < BK; ++i)
        {
            const float Aval = As[threadRowA * BK + i];
            for (uint j = 0; j < TILE; ++j)
            {
                threadRes[j] += Aval * Bs[i * BM + threadColA * TILE + j];
            }
        }

        __syncthreads();

        A += BK;
        B += BK * N;
    }
    for (uint j = 0; j < TILE; ++j)
    {
        const uint idx = (blockRowA * BM + threadRowA) * N + blockColA * BM + threadColA * TILE + j;
        C[idx] = alpha * threadRes[j] + beta * C[idx];
    }
}

void launch_gemm_4(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BM, BK
    // 每个thread横着多算一点
    // A的BM * BK和B的BK * BN同时加载，对应C的BM * BN，然后每个thread算(BM * BN) / (BM * BK) = BM / BK个
    // 为了方便，都用BM，BK计算

    assert(MM % BM == 0);
    assert(MN % BM == 0);
    assert(MK % BK == 0);
    assert(BM % BK == 0);
    // assert(BM == BN);
    // assert(TILE == BM / BK);
    dim3 block(BM * BK);
    dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BM)); // was (p.M + BM - 1) / BM, (p.N + BM - 1) / BM
    gemm_4<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
