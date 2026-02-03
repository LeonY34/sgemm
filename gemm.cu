#include <cuda_runtime.h>
#include <stdio.h>
#include <random>
#include <iostream>
#include <iomanip>
#include <cassert>

const uint BLSIZE = 32; // 32 * 32 = 1024
const uint SIZE = 4096;
// const uint BM = 64;
// const uint BK = 8;
// const uint BN = 64;
// const uint TM = 8;
// const uint TN = 8;
#ifndef BM
#define BM 64
#endif

#ifndef BK
#define BK 8
#endif

#ifndef BN
#define BN 64
#endif

#ifndef TM
#define TM 8
#endif

#ifndef TN
#define TN 8
#endif
std::mt19937 rnd(666778);
std::uniform_real_distribution<float> dis(-1.0, 1.0);

__global__ void gemm_1(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    // C[M * K] = alpha * A[M * N] * B[N * K] + beta * C[M * K]
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N)
    {
        float temp = 0.0;
        for (uint i = 0; i < K; ++i)
        {
            temp += A[K * x + i] * B[N * i + y];
            // temp += A[K * y + i] * B[N * i + y];
        }
        C[N * x + y] = alpha * temp + beta * C[N * x + y];
        // C[N * y + x] = alpha * temp + beta * C[N * y + x];
    } // 这里的瓶颈在A，为什么呢？
}

__global__ void gemm_2( // coalesce
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    // change the data access priority
    const uint y = blockIdx.x * blockDim.x + threadIdx.x;
    const uint x = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < M && y < N)
    {
        float temp = 0.0;
        for (uint i = 0; i < K; ++i)
        {
            temp += A[K * x + i] * B[N * i + y];
        }
        C[N * x + y] = alpha * temp + beta * C[N * x + y];
    }
}

__global__ void gemm_3(
    // shared memory, assuming M, N, K can be divided by 32.
    // assuming blockDim = (32, 32), BLSIZE = 32
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint threadRow = threadIdx.y;
    const uint threadCol = threadIdx.x;
    const uint blockRow = blockIdx.y;
    const uint blockCol = blockIdx.x;
    const uint x = blockRow * BLSIZE + threadRow;
    const uint y = blockCol * BLSIZE + threadCol;

    __shared__ float As[BLSIZE * BLSIZE]; // shared memory
    __shared__ float Bs[BLSIZE * BLSIZE];

    A += blockRow * BLSIZE * K;
    B += blockCol * BLSIZE;

    float temp = 0.0;

    for (uint bl = 0; bl < K; bl += BLSIZE)
    {
        As[threadRow * BLSIZE + threadCol] = A[threadRow * K + threadCol];
        Bs[threadRow * BLSIZE + threadCol] = B[threadRow * N + threadCol];
        __syncthreads(); // 让所有threads执行完这一行之后再继续

        for (uint i = 0; i < BLSIZE; ++i)
        {
            temp += As[threadRow * BLSIZE + i] * Bs[i * BLSIZE + threadCol];
        }
        __syncthreads();

        A += BLSIZE;
        B += BLSIZE * N;
    }
    C[x * N + y] = alpha * temp + beta * C[x * N + y];
}

__global__ void gemm_4(
    // shared memory, assuming M, N, K can be divided by BM and BK.
    // assuming blockDim = (BM * BK)
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint threadRowA = threadIdx.x / BK; // A矩阵的行列（和C相同）
    const uint threadColA = threadIdx.x % BK;
    const uint threadRowB = threadIdx.x / BM; // B矩阵的行列（只用于获取GMEM)
    const uint threadColB = threadIdx.x % BM;
    const uint blockRowA = blockIdx.x;
    const uint blockColA = blockIdx.y;
    // const uint TM = BM / BK;
    assert(TM == BM / BK);

    __shared__ float As[BM * BK]; // shared memory
    __shared__ float Bs[BK * BM];

    A += blockRowA * BM * K;
    B += blockColA * BM;

    float threadRes[TM] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        As[threadIdx.x] = A[threadRowA * K + threadColA]; // 从GMEM提取到SMEM
        Bs[threadIdx.x] = B[threadRowB * N + threadColB];
        __syncthreads(); // 让所有threads执行完这一行之后再继续

        for (uint i = 0; i < BK; ++i)
        {
            float Aval = As[threadRowA * BK + i]; // (R, i)
            for (uint j = 0; j < TM; ++j)
            {
                threadRes[j] += Aval * Bs[i * BM + threadColA * TM + j]; // (R, i) * (i, C * TM + j)
                // printf("blockRow = %d, blockCol = %d, threadRowA = %d, threadColA = %d, Calculate : A[%d][%d] * B[%d][%d] -> C[%d][%d]\n",
                //     blockRowA,
                //     blockColA,
                //     threadRowA,
                //     threadColA,
                //     threadRowA + blockRowA * BM,
                //     bl + i,
                //     bl + i,
                //     blockColA * BM + threadColA * TM + j,
                //     (blockRowA * BM + threadRowA), blockColA * BK + threadColA * TM + j);
            }
        }

        __syncthreads();

        A += BK;
        B += BK * N;
    }
    for (uint j = 0; j < TM; ++j)
    {
        const uint idx = (blockRowA * BM + threadRowA) * N + blockColA * BM + threadColA * TM + j;
        C[idx] = alpha * threadRes[j] + beta * C[idx];
    }
}

__global__ void gemm_4_2( // to write(with col first)
                          // shared memory, assuming M, N, K can be divided by BM and BK.
                          // assuming blockDim = (BM * BK)
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint threadRowA = threadIdx.x / BK; // A矩阵的行列
    const uint threadColA = threadIdx.x % BK;
    const uint threadRowB = threadIdx.x / BM; // B矩阵的行列
    const uint threadColB = threadIdx.x % BM;
    const uint blockRow = blockIdx.x;
    const uint blockCol = blockIdx.y;
    // const uint TM = BM / BK;
    assert(TM == BM / BK);

    __shared__ float As[BM * BK]; // shared memory
    __shared__ float Bs[BK * BM];

    A += blockRow * BM * K;
    B += blockCol * BM;

    float threadRes[TM] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        As[threadIdx.x] = A[threadRowA * K + threadColA]; // 从GMEM提取到SMEM
        Bs[threadIdx.x] = B[threadRowB * N + threadColB];
        __syncthreads(); // 让所有threads执行完这一行之后再继续

        for (uint i = 0; i < BK; ++i)
        {
            // float Aval = As[threadRowA * BK + i]; // (R, i)
            float Bval = Bs[i * BM + threadColB]; // (i, C)
            for (uint j = 0; j < TM; ++j)
            {
                // threadRes[j] += Aval * Bs[i * BM + threadColA * TM + j]; // (R, i) * (i, C * TM + j)
                threadRes[j] += As[(threadRowB * TM + j) * BK + i] * Bval; // (R * TM + j, i) * (i, C)
                // printf("blockRow = %d, blockCol = %d, threadRowA = %d, threadColA = %d, Calculate : A[%d][%d] * B[%d][%d] -> C[%d][%d]\n",
                //     blockRowA,
                //     blockColA,
                //     threadRowA,
                //     threadColA,
                //     threadRowA + blockRowA * BM,
                //     bl + i,
                //     bl + i,
                //     blockColA * BM + threadColA * TM + j,
                //     (blockRowA * BM + threadRowA), blockColA * BK + threadColA * TM + j);
            }
        }

        __syncthreads();

        A += BK;
        B += BK * N;
    }
    for (uint j = 0; j < TM; ++j)
    {
        // const uint idx = (blockRowA * BM + threadRowA) * N + blockColA * BM + threadColA * TM + j;
        const uint idx = (blockRow * BM + threadRowB * TM + j) * N + blockCol * BM + threadColB;
        C[idx] = alpha * threadRes[j] + beta * C[idx];
    }
}

__global__ void gemm_5( // 2d Block-tiling
                        // shared memory, assuming M, N, K can be divided by BM, BN and BK, respectively.
                        // assuming blockDim = (BM / TM * BM / TN) which is the tiles on both dims
                        // where TM, TN represents the values processed by the same thread on both dims
                        // every time it will load (BM * BK + BN * BK) values to the SMEM
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    // 和blog推荐的做法区别是，这个做法每个thread是跳着算的，而blog的做法是每个thread算一个tile
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    const uint threadRow = threadIdx.x / blockX; // [0, BM / TM]
    const uint threadCol = threadIdx.x % blockX; // [0, BN / TN]
    const uint threadPos = threadIdx.x;          // [0, BM * BN / TM / TN]
    const uint numThreads = blockX * blockY;     // BM * BN / TM / TN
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

    float regM[TM]; // expected to be loaded on registers
    float regN[TN];

    float threadRes[TM * TN] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        // load data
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
            const uint idx = (i * blockY) * N +
                             (j * blockX);
            C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
            // printf("blockIdx = (%d, %d), threadIdx = (%d, %d), calculates C[%d, %d]\n",
            //     blockIdx.x, blockIdx.y,
            //     threadRow, threadCol,
            //     blockIdx.x * BM + threadRow + i * BK,
            //     blockIdx.y * BN + threadCol + j * BK);
        }
    }
}

__global__ void gemm_5_2( // 2d Block-tiling, author's method
                          // shared memory, assuming M, N, K can be divided by BM, BN and BK, respectively.
                          // assuming blockDim = (BM / TM, BM / TN) which is the tiles on both dims
                          // where TM, TN represents the values processed by the same thread on both dims
                          // every time it will load (BM * BK + BN * BK) values to the SMEM
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    const uint threadRow = threadIdx.x / blockX; // [0, BM / TM]
    const uint threadCol = threadIdx.x % blockX; // [0, BN / TN]
    const uint threadPos = threadIdx.x;          // [0, BM * BN / TM / TN]
    const uint numThreads = blockX * blockY;     // BM * BN / TM / TN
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

    float regM[TM]; // expected to be loaded on registers
    float regN[TN];

    float threadRes[TM * TN] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        // load data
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
                regM[i] = As[(threadRow * TM + i) * BK + t];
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

    for (uint i = 0; i < TM; ++i)
    {
        for (uint j = 0; j < TN; ++j)
        {
            const uint idx = i * N +
                             j;
            C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
            // printf("blockIdx = (%d, %d), threadIdx = (%d, %d), calculates C[%d, %d]\n",
            //     blockIdx.x, blockIdx.y,
            //     threadRow, threadCol,
            //     blockIdx.x * BM + threadRow + i * BK,
            //     blockIdx.y * BN + threadCol + j * BK);
        }
    }
}

__global__ void gemm_5_origin( // 2d Block-tiling
                               // shared memory, assuming M, N, K can be divided by BM, BN and BK, respectively.
                               // assuming blockDim = (BK, BK) which is the tiles on both dims
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    // Warning: this kernel only works on BM, BN = 64 and BK = 8
    // const uint TM = BM / BK; // tile size on dim M
    // const uint TN = BN / BK; // tile size on dim n
    assert(TM == BM / BK);
    assert(TN == BN / BK);
    const uint threadRow = threadIdx.x / BK;
    const uint threadCol = threadIdx.x % BK;
    const uint threadPos = threadIdx.x;

    A += (blockIdx.x * BM) * K;
    B += blockIdx.y * BN;

    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    float regM[TM]; // expected to be loaded on registers
    float regN[TN];

    float threadRes[TM * TN] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        // load data (div into BK * BK blocks)
        for (uint i = 0; i < TM; ++i)
        {
            As[(threadRow + i * BK) * BK + threadCol] = A[(threadRow + i * BK) * K + threadCol];
        }
        // for (uint i = 0; i < TN; ++i) {
        //     Bs[threadRow * BN + threadCol + i * BK] = B[threadRow * N + threadCol + i * BK];
        // }
        for (uint i = 0; i < TN; ++i)
        { // only works for (64, 8, 64)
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

    // C += (blockIdx.x * BM + threadRow) * N + blockIdx.y * BN + threadCol;

    for (uint i = 0; i < TM; ++i)
    {
        for (uint j = 0; j < TN; ++j)
        {
            const uint idx = (blockIdx.x * BM + threadRow + i * BK) * N +
                             (blockIdx.y * BN + threadCol + j * BK);
            C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
            // printf("blockIdx = (%d, %d), threadIdx = (%d, %d), calculates C[%d, %d]\n",
            //     blockIdx.x, blockIdx.y,
            //     threadRow, threadCol,
            //     blockIdx.x * BM + threadRow + i * BK,
            //     blockIdx.y * BN + threadCol + j * BK);
        }
    }
}

__global__ void sgemm2DWarpTiling(int M, int N, int K, float alpha,
                                  const float *A, const float *B, float beta,
                                  float *C)
{
    // const int BM = 128;
    // const int BN = 128;
    // const int BK = 8;
    // const int TM = 8;
    // const int TN = 8;
    const uint cRow = blockIdx.y;
    const uint cCol = blockIdx.x;

    const uint totalResultsBlocktile = BM * BN;
    // A thread is responsible for calculating TM*TN elements in the blocktile
    const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

    // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
    // assert(numThreadsBlocktile == blockDim.x);

    // BN/TN are the number of threads to span a column
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    // allocate space for the current blocktile in smem
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Move blocktile to beginning of A's row and B's column
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // calculating the indices that this thread will load into SMEM
    const uint innerRowA = threadIdx.x / BK;
    const uint innerColA = threadIdx.x % BK;
    // calculates the number of rows of As that are being loaded in a single step
    // by a single block
    const uint strideA = numThreadsBlocktile / BK;
    const uint innerRowB = threadIdx.x / BN;
    const uint innerColB = threadIdx.x % BN;
    // for both As and Bs we want each load to span the full column-width, for
    // better GMEM coalescing (as opposed to spanning full row-width and iterating
    // across columns)
    const uint strideB = numThreadsBlocktile / BN;

    // allocate thread-local cache for results in registerfile
    float threadResults[TM * TN] = {0.0};
    // register caches for As and Bs
    float regM[TM] = {0.0};
    float regN[TN] = {0.0};

    // outer-most loop over block tiles
    for (uint bkIdx = 0; bkIdx < K; bkIdx += BK)
    {
        // populate the SMEM caches
        for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA)
        {
            As[(innerRowA + loadOffset) * BK + innerColA] =
                A[(innerRowA + loadOffset) * K + innerColA];
        }
        for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB)
        {
            Bs[(innerRowB + loadOffset) * BN + innerColB] =
                B[(innerRowB + loadOffset) * N + innerColB];
        }
        __syncthreads();

        // advance blocktile
        A += BK;     // move BK columns to right
        B += BK * N; // move BK rows down

        // calculate per-thread results
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx)
        {
            // block into registers
            for (uint i = 0; i < TM; ++i)
            {
                regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
            }
            for (uint i = 0; i < TN; ++i)
            {
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
            }
            for (uint resIdxM = 0; resIdxM < TM; ++resIdxM)
            {
                for (uint resIdxN = 0; resIdxN < TN; ++resIdxN)
                {
                    threadResults[resIdxM * TN + resIdxN] +=
                        regM[resIdxM] * regN[resIdxN];
                }
            }
        }
        __syncthreads();
    }

    // write out the results
    for (uint resIdxM = 0; resIdxM < TM; ++resIdxM)
    {
        for (uint resIdxN = 0; resIdxN < TN; ++resIdxN)
        {
            C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN] =
                alpha * threadResults[resIdxM * TN + resIdxN] +
                beta * C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN];
        }
    }
}

__global__ void __launch_bounds__(BM * BN / TM / TN) gemm_6( // 2d Block-tiling, author's method, with vectorization
                        // shared memory, assuming M, N, K can be divided by BM, BN and BK, respectively.
                        // assuming blockDim = (BM / TM, BM / TN) which is the tiles on both dims
                        // where TM, TN represents the values processed by the same thread on both dims
                        // every time it will load (BM * BK + BN * BK) values to the SMEM
                        // use vectorization
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    const uint threadRow = threadIdx.x / blockY; // [0, BM / TM]
    const uint threadCol = threadIdx.x % blockY; // [0, BN / TN]
    const uint threadPos = threadIdx.x;          // [0, BM * BN / TM / TN]
    const uint numThreads = blockX * blockY;     // BM * BN / TM / TN

    const uint numLoadsA = BK * BM / numThreads;
    const uint numLoadsB = BK * BN / numThreads;
    assert(numLoadsA <= BK && numLoadsA >= 4 && numLoadsB <= BN && numLoadsB >= 4);

    const uint innerRowA = threadPos / (BK / numLoadsA);
    const uint innerColA = threadPos % (BK / numLoadsA);
    const uint innerRowB = threadPos / (BN / numLoadsB);
    const uint innerColB = threadPos % (BN / numLoadsB); // vectorization merges 4 floats

    A += (blockIdx.x * BM) * K;
    B += blockIdx.y * BN;

    __shared__ float As[BK * BM]; // transpose for coalescing
    __shared__ float Bs[BK * BN];

    float regM[TM]; // expected to be loaded on registers
    float regN[TN];

    float threadRes[TM * TN] = {0.0};

    for (uint bl = 0; bl < K; bl += BK)
    {
        // load data
        // for (uint i = 0; i < BM; i += strideA)
        // {
        //     As[(innerRowA + i) * BK + innerColA] = A[(innerRowA + i) * K + innerColA];
        // }
        // for (uint i = 0; i < BK; i += strideB)
        // {
        //     Bs[(innerRowB + i) * BN + innerColB] = B[(innerRowB + i) * N + innerColB];
        // }
        for (uint i = 0; i < numLoadsA; i += 4)
        {
            const float4 vec = reinterpret_cast<const float4 *>(A + (innerRowA)*K + innerColA * numLoadsA + i)[0];
            // 这里注意了，我们不仅向量化，还可以顺便coalesce一下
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

    for (uint i = 0; i < TM; ++i) // 这里花的时间不少哦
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
    // for (uint i = 0; i < TM; ++i)
    // {
    //     for (uint j = 0; j < TN; ++j)
    //     {
    //         const uint idx = i * N +
    //                          j;
    //         C[idx] = alpha * threadRes[i * TN + j] + beta * C[idx];
    //         // printf("blockIdx = (%d, %d), threadIdx = (%d, %d), calculates C[%d, %d]\n",
    //         //     blockIdx.x, blockIdx.y,
    //         //     threadRow, threadCol,
    //         //     blockIdx.x * BM + threadRow + i * BK,
    //         //     blockIdx.y * BN + threadCol + j * BK);
    //     }
    // }
}

__global__ void sgemmVectorize(int M, int N, int K, float alpha, float *A,
                               float *B, float beta, float *C)
{
    // const int BM = 128;
    // const int BN = 128;
    // const int BK = 8;
    // const int TM = 8;
    // const int TN = 8;

    const uint cRow = blockIdx.y;
    const uint cCol = blockIdx.x;

    const uint totalResultsBlocktile = BM * BN;
    // A thread is responsible for calculating TM*TN elements in the blocktile
    const uint numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

    // ResultsPerBlock / ResultsPerThread == ThreadsPerBlock
    assert(numThreadsBlocktile == blockDim.x);

    // BN/TN are the number of threads to span a column
    const int threadCol = threadIdx.x % (BN / TN);
    const int threadRow = threadIdx.x / (BN / TN);

    // allocate space for the current blocktile in smem
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];

    // Move blocktile to beginning of A's row and B's column
    A += cRow * BM * K;
    B += cCol * BN;
    C += cRow * BM * N + cCol * BN;

    // calculating the indices that this thread will load into SMEM
    // we'll load 128bit / 32bit = 4 elements per thread at each step
    const uint innerRowA = threadIdx.x / (BK / 4);
    const uint innerColA = threadIdx.x % (BK / 4);
    // calculates the number of rows of As that are being loaded in a single step
    // by a single block
    // const uint rowStrideA = (numThreadsBlocktile * 4) / BK;
    const uint innerRowB = threadIdx.x / (BN / 4);
    const uint innerColB = threadIdx.x % (BN / 4);
    // for both As and Bs we want each load to span the full column-width, for
    // better GMEM coalescing (as opposed to spanning full row-width and iterating
    // across columns)
    // const uint rowStrideB = numThreadsBlocktile / (BN / 4);

    // allocate thread-local cache for results in registerfile
    float threadResults[TM * TN] = {0.0};
    float regM[TM] = {0.0};
    float regN[TN] = {0.0};

    // outer-most loop over block tiles
    for (uint bkIdx = 0; bkIdx < K; bkIdx += BK)
    {
        // populate the SMEM caches
        // transpose A while loading it
        float4 tmp =
            reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
        As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
        As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
        As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
        As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

        /*
         * Writing it as an unrolled loop has worse performance, because it doesn't
         * guarantee alignment of the loads
         * Bs[innerRowB * BN + innerColB * 4 + 0] =
         *    B[innerRowB * N + innerColB * 4 + 0];
         * Bs[innerRowB * BN + innerColB * 4 + 1] =
         *    B[innerRowB * N + innerColB * 4 + 1];
         * Bs[innerRowB * BN + innerColB * 4 + 2] =
         *    B[innerRowB * N + innerColB * 4 + 2];
         * Bs[innerRowB * BN + innerColB * 4 + 3] =
         *    B[innerRowB * N + innerColB * 4 + 3];
         */

        reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
            reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
        __syncthreads();

        // advance blocktile
        A += BK;     // move BK columns to right
        B += BK * N; // move BK rows down

        // calculate per-thread results
        for (uint dotIdx = 0; dotIdx < BK; ++dotIdx)
        {
            // block into registers
            for (uint i = 0; i < TM; ++i)
            {
                regM[i] = As[dotIdx * BM + threadRow * TM + i];
            }
            for (uint i = 0; i < TN; ++i)
            {
                regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
            }
            for (uint resIdxM = 0; resIdxM < TM; ++resIdxM)
            {
                for (uint resIdxN = 0; resIdxN < TN; ++resIdxN)
                {
                    threadResults[resIdxM * TN + resIdxN] +=
                        regM[resIdxM] * regN[resIdxN];
                }
            }
        }
        __syncthreads();
    }

    // write out the results
    for (uint resIdxM = 0; resIdxM < TM; resIdxM += 1)
    {
        for (uint resIdxN = 0; resIdxN < TN; resIdxN += 4)
        {
            // load C vector into registers
            float4 tmp = reinterpret_cast<float4 *>(
                &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0];
            // perform GEMM update in reg
            tmp.x = alpha * threadResults[resIdxM * TN + resIdxN] + beta * tmp.x;
            tmp.y = alpha * threadResults[resIdxM * TN + resIdxN + 1] + beta * tmp.y;
            tmp.z = alpha * threadResults[resIdxM * TN + resIdxN + 2] + beta * tmp.z;
            tmp.w = alpha * threadResults[resIdxM * TN + resIdxN + 3] + beta * tmp.w;
            // write back
            reinterpret_cast<float4 *>(
                &C[(threadRow * TM + resIdxM) * N + threadCol * TN + resIdxN])[0] =
                tmp;
        }
    }
}

bool judge(const uint M, const uint N, const uint K,
           const float *h_A, const float *h_B, const float *h_C,
           const float *ans_C, const float alpha, const float beta)
{
    uint x = rnd() % M;
    uint y = rnd() % N;
    float temp = 0.0;
    for (uint i = 0; i < K; ++i)
    {
        temp += h_A[x * K + i] * h_B[i * N + y];
    }
    return fabs(alpha * temp + beta * h_C[x * N + y] - ans_C[x * N + y]) < 1e-2;
}

bool judges(const uint M, const uint N, const uint K,
            const float *h_A, const float *h_B, const float *h_C,
            const float *ans_C, const float alpha, const float beta, const uint cnt)
{
    for (uint i = 0; i < cnt; ++i)
    {
        if (!judge(M, N, K, h_A, h_B, h_C, ans_C, alpha, beta))
        {
            return false;
        }
    }
    return true;
}
void printMatrix(const uint M, const uint N, const float *matrix)
{
    std::cout << "Printing Matrix..." << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    for (uint i = 0; i < M; ++i)
    {
        for (uint j = 0; j < N; ++j)
        {
            std::cout << std::setw(6) << matrix[i * N + j];
        }
        std::cout << std::endl;
    }
}

void MyImp(const uint M, const uint N, const uint K,
           const float *h_A, const float *h_B, const float *h_C,
           float *ans_C, const float alpha, const float beta)
{

    // printf("My implementation:\n");
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    // transport
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, M * N * sizeof(float), cudaMemcpyHostToDevice);

    // calc1
    // dim3 block(BLSIZE, BLSIZE);
    // dim3 grid((M + BLSIZE - 1) / BLSIZE, (N + BLSIZE - 1) / BLSIZE);
    // gemm_1<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc2
    // swap the two dims
    // dim3 grid((N + BLSIZE - 1) / BLSIZE, (M + BLSIZE - 1) / BLSIZE);
    // dim3 block(BLSIZE, BLSIZE);
    // gemm_2<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc3
    // swap the two dims
    // dim3 grid((N + BLSIZE - 1) / BLSIZE, (M + BLSIZE - 1) / BLSIZE);
    // dim3 block(BLSIZE, BLSIZE);
    // gemm_3<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc4
    // dim3 grid((M + BM - 1) / BM, (N + BM - 1) / BM);
    // dim3 block(BM * BK);
    // gemm_4<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc4_2
    // dim3 grid((M + BM - 1) / BM, (N + BM - 1) / BM);
    // dim3 block(BM * BK);
    // gemm_4_2<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc5
    // const uint blockX = BM / TM;
    // const uint blockY = BN / TN;
    // dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    // dim3 block(blockX * blockY);
    // gemm_5<<<grid, block>>>(M, N, K,
    //                           d_A, d_B, d_C, alpha, beta);

    // clac5_2
    // dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    // dim3 block(BK, BK);
    // gemm_5_2<<<grid, block>>>(M, N, K,
    //     d_A, d_B, d_C, alpha, beta);

    // calc5_author
    // const uint blockX = BM / TM;
    // const uint blockY = BN / TN;
    // dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    // dim3 block(blockX * blockY);
    // sgemm2DWarpTiling<<<grid, block>>>(
    //     M, N, K, alpha, d_A, d_B, beta, d_C
    // );

    // calc6
    const uint blockX = BM / TM;
    const uint blockY = BN / TN;
    dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    dim3 block(blockX * blockY);
    gemm_6<<<grid, block>>>(M, N, K,
                            d_A, d_B, d_C, alpha, beta);

    // calc6_author
    // const uint blockX = BM / TM;
    // const uint blockY = BN / TN;
    // dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    // dim3 block(blockX * blockY);
    // sgemmVectorize<<<grid, block>>>(
    //     M, N, K, alpha, d_A, d_B, beta, d_C
    // );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA kernel launch error: %s\n", cudaGetErrorString(err));
    }
    cudaDeviceSynchronize();
    // trans back
    cudaMemcpy(ans_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // judge
    // printMatrix(M, N, ans_C);
    printf(judges(M, N, K, h_A, h_B, h_C, ans_C, alpha, beta, 10) ? "GOOD\n" : "BAD\n");

    // printMatrix(M, K, h_A);
    // printMatrix(K, N, h_B);
    // printMatrix(M, N, h_C);
    // printMatrix(M, N, ans_C);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

int main()
{

    // malloc on host
    float *h_A, *h_B, *h_C, *ans_C;
    float alpha = 0.4f, beta = 0.6f;
    h_A = (float *)malloc(SIZE * SIZE * sizeof(float));
    h_B = (float *)malloc(SIZE * SIZE * sizeof(float));
    h_C = (float *)malloc(SIZE * SIZE * sizeof(float));
    ans_C = (float *)malloc(SIZE * SIZE * sizeof(float));

    // init
    for (int i = 0; i < SIZE * SIZE; ++i)
    {
        h_A[i] = dis(rnd);
        h_B[i] = dis(rnd);
        h_C[i] = dis(rnd);
    }

    MyImp(SIZE, SIZE, SIZE, h_A, h_B, h_C, ans_C, alpha, beta);

    free(h_A);
    free(h_B);
    free(h_C);
    free(ans_C);

    return 0;
}
