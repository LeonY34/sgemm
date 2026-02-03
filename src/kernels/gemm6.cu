#include "gemm_kernels.cuh"

__global__ void __launch_bounds__(BM * BN / TM / TN) gemm_6(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    const uint threadRow = threadIdx.x / blockY;
    const uint threadCol = threadIdx.x % blockY;
    const uint threadPos = threadIdx.x;
    const uint numThreads = blockX * blockY;

    const uint numLoadsA = BK * BM / numThreads;
    const uint numLoadsB = BK * BN / numThreads;
    // assert(numLoadsA <= BK && numLoadsA >= 4 && numLoadsB <= BN && numLoadsB >= 4);

    const uint innerRowA = threadPos / (BK / numLoadsA);
    const uint innerColA = threadPos % (BK / numLoadsA);
    const uint innerRowB = threadPos / (BN / numLoadsB);
    const uint innerColB = threadPos % (BN / numLoadsB);

    A += (blockIdx.x * BM) * K;
    B += blockIdx.y * BN;

    __shared__ float As[BK * BM];
    __shared__ float Bs[BK * BN];

    float regM[TM];
    float regN[TN];

    float threadRes[TM * TN] = {0.0f};

    for (uint bl = 0; bl < K; bl += BK)
    {
        for (uint i = 0; i < numLoadsA; i += 4)
        {
            const float4 vec = reinterpret_cast<const float4 *>(A + (innerRowA)*K + innerColA * numLoadsA + i)[0];
            As[(innerColA * numLoadsA + i + 0) * BM + innerRowA] = vec.x;
            As[(innerColA * numLoadsA + i + 1) * BM + innerRowA] = vec.y;
            As[(innerColA * numLoadsA + i + 2) * BM + innerRowA] = vec.z;
            As[(innerColA * numLoadsA + i + 3) * BM + innerRowA] = vec.w;
        }

        for (uint i = 0; i < numLoadsB; i += 4)
        {
            reinterpret_cast<float4 *>(Bs + innerRowB * BN + (innerColB * numLoadsB + i))[0] =
                reinterpret_cast<const float4 *>(B + innerRowB * N + (innerColB * numLoadsB + i))[0];
        }

        __syncthreads();

        for (uint t = 0; t < BK; ++t)
        {
            for (uint i = 0; i < TM; ++i)
            {
                regM[i] = As[t * BM + threadRow * TM + i];
            }
            for (uint i = 0; i < TN; ++i)
            {
                regN[i] = Bs[t * BN + threadCol * TN + i];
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

    C += (blockIdx.x * BM + threadRow * TM) * N + blockIdx.y * BN + threadCol * TN;

    assert(TN >= 4);

    for (uint i = 0; i < TM; ++i)
    {
        for (uint j = 0; j < TN; j += 4)
        {
            float4 Ctmp = reinterpret_cast<float4 *>(C + i * N + j)[0];
            Ctmp.x = alpha * threadRes[i * TN + j + 0] + beta * Ctmp.x;
            Ctmp.y = alpha * threadRes[i * TN + j + 1] + beta * Ctmp.y;
            Ctmp.z = alpha * threadRes[i * TN + j + 2] + beta * Ctmp.z;
            Ctmp.w = alpha * threadRes[i * TN + j + 3] + beta * Ctmp.w;
            reinterpret_cast<float4 *>(C + i * N + j)[0] = Ctmp;
        }
    }
}

void launch_gemm_6(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires: MM, MN, MK, BM, BN, BK, TM, TN
    // 在gemm_5_2的基础上，使用向量化load/store，一次加载/储存4个
    assert(MM % BM == 0);
    assert(MN % BN == 0);
    assert(MK % BK == 0);
    assert(BM % TM == 0);
    assert(BN % TN == 0);
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    assert((BM * BK) % (blockX * blockY * 4) == 0);
    assert((BN * BK) % (blockX * blockY * 4) == 0);
    assert((blockX * blockY * 4) % BN == 0);
    assert((blockX * blockY * 4) % BK == 0);
    assert(BN % 4 == 0);
    assert(BK % 4 == 0);
    dim3 block(blockX * blockY);
    dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BN)); // was (p.M + BM - 1) / BM, (p.N + BN - 1) / BN
    gemm_6<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
    // 
}
