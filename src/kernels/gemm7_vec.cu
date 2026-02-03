#include "gemm_kernels.cuh"
#include <stdio.h>

// constexpr uint MM = 4096;
// constexpr uint MN = 4096;
// constexpr uint MK = 4096;
// constexpr uint BM = 64;
// constexpr uint BK = 8;
// constexpr uint BN = 128;
// constexpr uint TM = 4;
// constexpr uint TN = 4;
// constexpr uint WM = 32;
// constexpr uint WN = 64;
// constexpr uint WMITER = 2;
// constexpr uint WARPSIZE = 32;

constexpr uint WNITER = WM * WN / (TM * TN * WMITER * WARPSIZE);

// MM=${MM:-4096}
// MN=${MN:-4096}
// MK=${MK:-4096}
// BlockX=${BlockX:-8}
// BlockY=${BlockY:-8}
// BM=${BM:-64}
// BK=${BK:-8}
// BN=${BN:-128}
// TM=${TM:-4}
// TN=${TN:-4}
// WM=${WM:-32}
// WN=${WN:-64}
// WMITER=${WMITER:-2}


__global__ void __launch_bounds__(BM * BN / WM / WN * WARPSIZE) gemm_7_vec(
    const uint M, const uint N, const uint K,
    const float *A, const float *B, float *C,
    const float alpha, const float beta)
{
    // const uint blockX = blockDim.y;
    // const uint blockY = blockDim.x;
    // const uint threadNum = threadIdx.x;

    // // block and thread position
    // const uint blockRow = blockIdx.y;
    // const uint blockCol = blockIdx.x;
    // // const uint threadCol = threadNum % blockY;
    // // const uint threadRow = threadNum / blockX;
    
    // // warp position
    // const uint warpX = WM / (WMITER * TM); // number of threads needed in vertical direction
    // const uint warpY = WN / (WNITER * TN);
    // const uint warpIdx = threadNum / WARPSIZE;
    // const uint warpRow = warpIdx / (BN / WN);
    // const uint warpCol = warpIdx % (BN / WN);
    // const uint wthreadNum = threadNum % WARPSIZE;
    // const uint wthreadRow = wthreadNum / warpY;
    // const uint wthreadCol = wthreadNum % warpY;
    // const uint warpSubX = WM / WMITER; // 每一次遍历WMITER时，warp在垂直方向上处理的跨度
    // const uint warpSubY = WN / WNITER;

    // // load data
    // const uint loadsPerRowA = BK / 4;
    // const uint loadRowA = threadNum / loadsPerRowA;
    // const uint loadColA = threadNum % loadsPerRowA;
    // const uint numLoadsA = BM * BK / (blockX * blockY * 4);
    // const uint rowsPerLoadA = BM / numLoadsA;

    // const uint loadsPerRowB = BN / 4;
    // const uint loadRowB = threadNum / loadsPerRowB;
    // const uint loadColB = threadNum % loadsPerRowB;
    // const uint numLoadsB = BN * BK / (blockX * blockY * 4);
    // const uint rowsPerLoadB = BK / numLoadsB;


    // attempt 2 --------------------------
    // // It is shocking that the compiler is not able to optimize the above code with several const variables.
    // // const uint blockX = blockDim.y;
    // // const uint blockY = blockDim.x;
    // // const uint threadNum = threadIdx.x;

    // // block and thread position
    // // const uint blockRow = blockIdx.y;
    // // const uint blockCol = blockIdx.x;
    // // const uint threadCol = threadNum % blockY;
    // // const uint threadRow = threadNum / blockX;
    
    // // warp position
    // constexpr uint warpX = WM / (WMITER * TM); // number of threads needed in vertical direction
    // constexpr uint warpY = WN / (WNITER * TN);
    // const uint warpIdx = threadIdx.x / WARPSIZE;
    // const uint warpRow = warpIdx / (BN / WN);
    // const uint warpCol = warpIdx % (BN / WN);
    // const uint wthreadNum = threadIdx.x % WARPSIZE;
    // const uint wthreadRow = wthreadNum / warpY;
    // const uint wthreadCol = wthreadNum % warpY;
    // constexpr uint warpSubX = WM / WMITER; // 每一次遍历WMITER时，warp在垂直方向上处理的跨度
    // constexpr uint warpSubY = WN / WNITER;

    // // load data
    // constexpr uint loadsPerRowA = BK / 4;
    // const uint loadRowA = threadIdx.x / loadsPerRowA;
    // const uint loadColA = threadIdx.x % loadsPerRowA;
    // constexpr uint numLoadsA = BM * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    // constexpr uint rowsPerLoadA = BM / numLoadsA;

    // const uint loadsPerRowB = BN / 4;
    // const uint loadRowB = threadIdx.x / loadsPerRowB;
    // const uint loadColB = threadIdx.x % loadsPerRowB;
    // constexpr uint numLoadsB = BN * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    // constexpr uint rowsPerLoadB = BK / numLoadsB;

    // attempt 3: see if constexpr helps
    // // actually it does not help much...
    // // so what makes attempt2 so faster than attempt1???

    // // warp position
    // const uint warpX = WM / (WMITER * TM); // number of threads needed in vertical direction
    // const uint warpY = WN / (WNITER * TN);
    // const uint warpIdx = threadIdx.x / WARPSIZE;
    // const uint warpRow = warpIdx / (BN / WN);
    // const uint warpCol = warpIdx % (BN / WN);
    // const uint wthreadNum = threadIdx.x % WARPSIZE;
    // const uint wthreadRow = wthreadNum / warpY;
    // const uint wthreadCol = wthreadNum % warpY;
    // const uint warpSubX = WM / WMITER; // 每一次遍历WMITER时，warp在垂直方向上处理的跨度
    // const uint warpSubY = WN / WNITER;

    // // load data
    // const uint loadsPerRowA = BK / 4;
    // const uint loadRowA = threadIdx.x / loadsPerRowA;
    // const uint loadColA = threadIdx.x % loadsPerRowA;
    // const uint numLoadsA = BM * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    // const uint rowsPerLoadA = BM / numLoadsA;

    // const uint loadsPerRowB = BN / 4;
    // const uint loadRowB = threadIdx.x / loadsPerRowB;
    // const uint loadColB = threadIdx.x % loadsPerRowB;
    // const uint numLoadsB = BN * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    // const uint rowsPerLoadB = BK / numLoadsB;

    // attempt 4: try to achieve attempt 2 with the least edits to attempt 1

    // const uint blockX = blockDim.y;
    // const uint blockY = blockDim.x;
    const uint threadNum = threadIdx.x;

    // block and thread position
    const uint blockRow = blockIdx.y;
    const uint blockCol = blockIdx.x;
    // const uint threadCol = threadNum % blockY;
    // const uint threadRow = threadNum / blockX;
    
    // warp position
    const uint warpX = WM / (WMITER * TM); // number of threads needed in vertical direction
    const uint warpY = WN / (WNITER * TN);
    const uint warpIdx = threadNum / WARPSIZE;
    const uint warpRow = warpIdx / (BN / WN);
    const uint warpCol = warpIdx % (BN / WN);
    const uint wthreadNum = threadNum % WARPSIZE;
    const uint wthreadRow = wthreadNum / warpY;
    const uint wthreadCol = wthreadNum % warpY;
    const uint warpSubX = WM / WMITER; // 每一次遍历WMITER时，warp在垂直方向上处理的跨度
    const uint warpSubY = WN / WNITER;

    // load data
    const uint loadsPerRowA = BK / 4;
    const uint loadRowA = threadNum / loadsPerRowA;
    const uint loadColA = threadNum % loadsPerRowA;
    const uint numLoadsA = BM * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    const uint rowsPerLoadA = BM / numLoadsA;

    const uint loadsPerRowB = BN / 4;
    const uint loadRowB = threadNum / loadsPerRowB;
    const uint loadColB = threadNum % loadsPerRowB;
    const uint numLoadsB = BN * BK / ((BM * BN / WM / WN * WARPSIZE) * 4);
    const uint rowsPerLoadB = BK / numLoadsB;

    // offset (row-major: A[MxK], B[KxN], C[MxN])
    A += blockIdx.y * BM * MK;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * MN + blockIdx.x * BN;

    // shared memory
    __shared__ float As[BM * BK], Bs[BN * BK];

    // registers
    float regA[WMITER * TM] = {}, regB[WNITER * TN] = {}, regRes[WMITER * TM * WNITER * TN] = {};

    for (uint bl = 0; bl < MK; bl += BK) {
        // load from gmem
        __syncthreads();
        // for (uint lda = 0; lda < numLoadsA; ++lda) {
        //     const float4 tmp = reinterpret_cast<const float4*>(A + (lda * rowsPerLoadA + loadRowA) * K + loadColA * 4)[0];
            
        //     As[(loadColA * 4 + 0) * BM + lda * rowsPerLoadA + loadRowA] = tmp.x;
        //     As[(loadColA * 4 + 1) * BM + lda * rowsPerLoadA + loadRowA] = tmp.y;
        //     As[(loadColA * 4 + 2) * BM + lda * rowsPerLoadA + loadRowA] = tmp.z;
        //     As[(loadColA * 4 + 3) * BM + lda * rowsPerLoadA + loadRowA] = tmp.w;
        // }
        // for (uint ldb = 0; ldb < numLoadsB; ++ldb) {
        //     reinterpret_cast<float4*>(Bs + (ldb * rowsPerLoadB + loadRowB) * BN + loadColB * 4)[0]
        //     = reinterpret_cast<const float4*>(B + (ldb * rowsPerLoadB + loadRowB) * N + loadColB * 4)[0];
        // }

        for (uint offsetA = 0; offsetA < BM; offsetA += rowsPerLoadA) {
            const float4 tmp = reinterpret_cast<const float4*>(A + (offsetA + loadRowA) * MK + loadColA * 4)[0];
            
            As[(loadColA * 4 + 0) * BM + offsetA + loadRowA] = tmp.x;
            As[(loadColA * 4 + 1) * BM + offsetA + loadRowA] = tmp.y;
            As[(loadColA * 4 + 2) * BM + offsetA + loadRowA] = tmp.z;
            As[(loadColA * 4 + 3) * BM + offsetA + loadRowA] = tmp.w;
        }
        for (uint offsetB = 0; offsetB < BK; offsetB += rowsPerLoadB) {
            reinterpret_cast<float4*>(Bs + (offsetB + loadRowB) * BN + loadColB * 4)[0]
            = reinterpret_cast<const float4*>(B + (offsetB + loadRowB) * MN + loadColB * 4)[0];
        }
        __syncthreads();

        // loop over BK
        for (uint t = 0; t < BK; ++t) {
            // load into regs
            for (uint im = 0; im < WMITER; ++im) {
                for (uint jm = 0; jm < TM; jm += 4) {
                    // regA[im * TM + jm] = As[t * BM + (warpRow * WM + im * warpSubX + wthreadRow * TM + jm)];
                    float4 Atmp = reinterpret_cast<const float4*>(As + t * BM + (warpRow * WM + im * warpSubX + wthreadRow * TM + jm))[0];
                    regA[im * TM + jm + 0] = Atmp.x;
                    regA[im * TM + jm + 1] = Atmp.y;
                    regA[im * TM + jm + 2] = Atmp.z;
                    regA[im * TM + jm + 3] = Atmp.w;
                }
            }    
            for (uint in = 0; in < WNITER; ++in) {
                for (uint jn = 0; jn < TN; jn += 4) {
                    // regB[in * TN + jn] = Bs[t * BN + (warpCol * WN + in * warpSubY + wthreadCol * TN + jn)];
                    float4 Btmp = reinterpret_cast<const float4*>(Bs + t * BN + (warpCol * WN + in * warpSubY + wthreadCol * TN + jn))[0];
                    regB[in * TN + jn + 0] = Btmp.x;
                    regB[in * TN + jn + 1] = Btmp.y;
                    regB[in * TN + jn + 2] = Btmp.z;
                    regB[in * TN + jn + 3] = Btmp.w;
                }
            }

            // calculate the outer product
            // for (uint im = 0; im < WMITER; ++im) {
            //     for (uint in = 0; in < WNITER; ++in) {
            //         for (uint jm = 0; jm < TM; ++jm) {
            //             for (uint jn = 0; jn < TN; ++jn) {
            //                 regRes[(im * WNITER + in) * TM * TN + jm * TN + jn] += 
            //                     regA[im * TM + jm] * regB[in * TN + jn];
            //             }
            //         }
            //     }
            // }
            // bad approach, very slow (too complex for the compiler to optimize)
            // #pragma unroll
            for (uint im = 0; im < WMITER; ++im) {
                // #pragma unroll
                for (uint in = 0; in < WNITER; ++in) {
                    // #pragma unroll
                    for (uint jm = 0; jm < TM; ++jm) {
                        // #pragma unroll
                        for (uint jn = 0; jn < TN; ++jn) {
                            regRes[(im * TM + jm) * (TN * WNITER) + (in * TN + jn)] += 
                                regA[im * TM + jm] * regB[in * TN + jn];
                        }
                    }
                }
            }
        }

        A += BK;
        B += BK * MN;
    }

    // store results
    // for (uint im = 0; im < WMITER; ++im) {
    //     for (uint in = 0; in < WNITER; ++in) {
    //         const uint outerOffset = (warpRow * WM + im * warpSubX + wthreadRow * TM) * N
    //             + (warpCol * WN + in * warpSubY + wthreadCol * TN);
    //         for (uint jm = 0; jm < TM; ++jm) {
    //             for (uint jn = 0; jn < TN; jn += 4) {
    //                 float4 Ctmp = reinterpret_cast<float4*>(C + outerOffset + jm * N + jn)[0];
    //                 const float4* Rtmp = reinterpret_cast<const float4*>(regRes + (im * WNITER + in) * TM * TN + jm * TN + jn);
    //                 Ctmp.x = alpha * Rtmp->x + beta * Ctmp.x;
    //                 Ctmp.y = alpha * Rtmp->y + beta * Ctmp.y;
    //                 Ctmp.z = alpha * Rtmp->z + beta * Ctmp.z;
    //                 Ctmp.w = alpha * Rtmp->w + beta * Ctmp.w;
    //                 reinterpret_cast<float4*>(C + outerOffset + jm * N + jn)[0] = Ctmp;
    //             }
    //         }
    //     }
    // }

    for (uint im = 0; im < WMITER; ++im) {
        for (uint in = 0; in < WNITER; ++in) {
            float* C_base = C + (warpRow * WM + im * warpSubX + wthreadRow * TM) * MN
                + (warpCol * WN + in * warpSubY + wthreadCol * TN);
            for (uint jm = 0; jm < TM; ++jm) {
                for (uint jn = 0; jn < TN; jn += 4) {
                    float4 Ctmp = reinterpret_cast<float4*>(C_base + jm * MN + jn)[0];
                    const float4* Rtmp = reinterpret_cast<const float4*>(regRes + (im * TM + jm) * (TN * WNITER) + (in * TN + jn));
                    Ctmp.x = alpha * Rtmp->x + beta * Ctmp.x;
                    Ctmp.y = alpha * Rtmp->y + beta * Ctmp.y;
                    Ctmp.z = alpha * Rtmp->z + beta * Ctmp.z;
                    Ctmp.w = alpha * Rtmp->w + beta * Ctmp.w;
                    reinterpret_cast<float4*>(C_base + jm * MN + jn)[0] = Ctmp;
                }
            }
        }
    }
    
}

void launch_gemm_7_vec(const GemmParams &p, const float *A, const float *B, float *C, cudaStream_t stream)
{
    // requires: MM, MN, MK, BM, BN, BK, TM, TN, WM, WN, WMITER
    // 1. 每次尝试加载A(BM*BK)和B(BN*BK)的数据到SMEM；
    // 2. 接下来iterate over BK，对于每一个t，我们需要求解当前对应两个向量的外积；
    // 3. 把BM*BN的块分为小块，每块大小为WM*WN，交给一个warp处理；
    // 4. 把每个warp要计算的东西分成WMITER*WNITER块，迭代处理每一块；
    // 5. 最后每个thread处理TM*TN个元素.
    // WM / (WMITER * TM) 是竖着需要的thread数量；
    // WN / (WNITER * TN) 是横着需要的thread数量，两者乘积为WARPSIZE。
    // block内thread数量为(BM / WM) * (BN / WN) * WARPSIZE
    // printf("?????\n");
    assert(MM % BM == 0);
    assert(MN % BN == 0);
    assert(MK % BK == 0);
    assert(BM % WM == 0);
    assert(BN % WN == 0);
    assert(WM % WMITER == 0);
    assert(WM % (WMITER * TM) == 0);
    assert(WN % TN == 0);
    assert(WM * WN % (TM * TN * WMITER * WARPSIZE) == 0);
    assert(WNITER == WM * WN / (TM * TN * WMITER * WARPSIZE));
    const uint blockX = BM / (WMITER * TM);
    const uint blockY = BN / (WNITER * TN);
    assert((BM * BK) % (blockX * blockY * 4) == 0);
    assert((BN * BK) % (blockX * blockY * 4) == 0);
    const uint numloadsA = (BM * BK) / (blockX * blockY * 4);
    const uint numloadsB = (BN * BK) / (blockX * blockY * 4);
    assert(BM % numloadsA == 0);
    assert(BK % numloadsB == 0);
    assert((blockX * blockY * 4) % BN == 0);
    assert((blockX * blockY * 4) % BK == 0);
    assert(BN % 4 == 0);
    assert(BK % 4 == 0);
    assert(TN % 4 == 0); // 保证可以使用 float4 存储
    assert(TM % 4 == 0);
    // printf("Launching gemm7 with BM=%u, BN=%u, BK=%u, TM=%u, TN=%u, WM=%u, WN=%u, WMITER=%u, WNITER=%u, blockDim=(%u,%u), numloadsA=%u, numloadsB=%u\n",
    //     BM, BN, BK, TM, TN, WM, WN, WMITER, WNITER, blockX, blockY, numloadsA, numloadsB);
    dim3 block(blockX * blockY);
    // dim3 grid(CEIL_DIV(p.M, BM), CEIL_DIV(p.N, BN));
    dim3 grid(CEIL_DIV(p.N, BN), CEIL_DIV(p.M, BM)); // 注意这里的顺序，和kernel内的blockRow/blockCol对应
    gemm_7_vec<<<grid, block, 0, stream>>>(p.M, p.N, p.K, A, B, C, p.alpha, p.beta);
    // the third parameter is the bytes of dynamic shared memory
}
