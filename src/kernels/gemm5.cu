#include "gemm_kernels.cuh"

__global__ void gemm_5(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    const uint threadRow = threadIdx.x / blockX;
    const uint threadCol = threadIdx.x % blockX;
    const uint threadPos = threadIdx.x;
    const uint numThreads = blockX * blockY;
    const uint strideA = numThreads / BK;
    const uint strideB = numThreads / BN;

    const uint innerRowA = threadPos / BK;
    const uint innerColA = threadPos % BK;
    const uint innerRowB = threadPos / BN;
    const uint innerColB = threadPos % BN;

    A += (blockIdx.x * BM) * K;
    B += blockIdx.y * BN;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    float regM[TM];
    float regN[TN];

    float threadRes[TM * TN] = {0.0f};

    for (uint bl = 0; bl < K; bl += BK)
    {
        for (uint i = 0; i < BM; i += strideA)
        {
            As[(innerRowA + i) * BK + innerColA] = A[(innerRowA + i) * K + innerColA];
        }
        for (uint i = 0; i < BK; i += strideB)
        {
            Bs[(innerRowB + i) * BN + innerColB] = B[(innerRowB + i) * N + innerColB];
        }

        __syncthreads();

        for (uint t = 0; t < BK; ++t)
        {
            for (uint i = 0; i < TM; ++i)
            {
                regM[i] = As[(threadRow + i * blockY) * BK + t];
            }
            for (uint i = 0; i < TN; ++i)
            {
                regN[i] = Bs[t * BN + threadCol + i * blockX];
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

    C += (blockIdx.x * BM + threadRow) * N + blockIdx.y * BN + threadCol;

    for (uint i = 0; i < TM; ++i)
    {
        for (uint j = 0; j < TN; ++j)
        {
            const uint idx = (i * blockY) * N + (j * blockX);
            C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
        }
    }
}

void launch_gemm_5(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires MM, MN, MK, BM, BN, BK, TM, TN
    // 计算分为三步：
    // 1. 加载数据到SMEM，A要加载BM * BK个，B要加载BN * BK个；
    // 2. 加载到寄存器，每个thread负责计算TM*TN内的数据，遍历[0,BK-1]，每次从A和B分别加载TM和TN个数据；
    // 3. 计算到临时变量reg，总共TM*TN个数据。
    // 和gemm5的区别：
    // gemm5让每个thread跳着算，来保证coalesce；
    // gemm5_2让每个thread算连续的块
    // 理论上gemm5更加coalesced，但是实测没有明显区别
    assert(MM % BM == 0);
    assert(MN % BN == 0);
    assert(MK % BK == 0);
    assert(BM % TM == 0);
    assert(BN % TN == 0);
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    assert((BM * BK) % (blockX * blockY) == 0);
    assert((BN * BK) % (blockX * blockY) == 0);
    assert(blockX * blockY % BN == 0);
    assert(blockX * blockY % BK == 0);
    // 加载数据时，我们希望每个block内的thread至少能加载一行数据
    dim3 block(blockX * blockY);
    dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BN)); // was (p.M + BM - 1) / BM, (p.N + BN - 1) / BN
    gemm_5<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
}
