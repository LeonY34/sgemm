#include "gemm_kernels.cuh"

__global__ void gemm_4_2(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint threadRowA = threadIdx.x / BK;
    const uint threadColA = threadIdx.x % BK;
    const uint threadRowB = threadIdx.x / BM;
    const uint threadColB = threadIdx.x % BM;
    const uint blockRow = blockIdx.x;
    const uint blockCol = blockIdx.y;
    assert(TM == BM / BK);

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BM];

    A += blockRow * BM * K;
    B += blockCol * BM;

    float threadRes[TM] = {0.0f};

    for (uint bl = 0; bl < K; bl += BK)
    {
        As[threadIdx.x] = A[threadRowA * K + threadColA];
        Bs[threadIdx.x] = B[threadRowB * N + threadColB];
        __syncthreads();

        for (uint i = 0; i < BK; ++i)
        {
            const float Bval = Bs[i * BM + threadColB];
            for (uint j = 0; j < TM; ++j)
            {
                threadRes[j] += As[(threadRowB * TM + j) * BK + i] * Bval;
            }
        }

        __syncthreads();

        A += BK;
        B += BK * N;
    }
    for (uint j = 0; j < TM; ++j)
    {
        const uint idx = (blockRow * BM + threadRowB * TM + j) * N + blockCol * BM + threadColB;
        C[idx] = alpha * threadRes[j] + beta * C[idx];
    }
}

void launch_gemm_4_2(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BM, BK
    // 每个thread竖着多算一点
    // A的BM * BK和B的BK * BN同时加载，对应C的BM * BN，然后每个thread算(BM * BN) / (BM * BK) = BM / BK个
    // 为了方便，都用BM，BK计算
    assert(MM % BM == 0);
    assert(MN % BM == 0);
    assert(MK % BK == 0);
    assert(BM % BK == 0);
    dim3 block(BM * BK);
    dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BM)); // was (p.M + BM - 1) / BM, (p.N + BM - 1) / BM
    gemm_4_2<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
