#pragma once

#include <cuda_runtime.h>
#include <cassert>

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

// using uint = unsigned int;

#ifndef MM
#define MM 5
#endif

#ifndef MN
#define MN 5
#endif

#ifndef MK
#define MK 5
#endif

#ifndef BlockX
#define BlockX 5
#endif

#ifndef BlockY
#define BlockY 5
#endif

#ifndef BM
#define BM 5
#endif

#ifndef BK
#define BK 5
#endif

#ifndef BN
#define BN 5
#endif

#ifndef TM
#define TM 5
#endif

#ifndef TN
#define TN 5
#endif

#ifndef WM
#define WM 5
#endif

#ifndef WN
#define WN 5
#endif

#ifndef WMITER
#define WMITER 5
#endif

#ifndef KernelNum
#define KernelNum 1
#endif

#ifndef ALPHA
#define ALPHA 0.4
#endif

#ifndef BETA
#define BETA 0.6
#endif

#define WARPSIZE 32

struct GemmParams {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
};

using GemmLauncher = void (*)(const GemmParams &, const float *, const float *, float *, cudaStream_t);

void launch_gemm_0(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_1(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_2(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_3(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_4(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_4_2(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_5(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_5_2(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_5_origin(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_sgemm2DWarpTiling(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_6(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_7(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_7_2(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_gemm_7_vec(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_sgemmVectorize(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
void launch_sgemmWarpTiling(const GemmParams &, const float *, const float *, float *, cudaStream_t stream);
