#include "gemm_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef DEFAULT_KERNEL
#define DEFAULT_KERNEL "gemm6" // build-time default
#endif

struct HostMatrices {
    std::vector<float> A;
    std::vector<float> B;
    std::vector<float> C;
    std::vector<float> Out;
};

inline void cudaCheck(cudaError_t err, const char *msg)
{
    if (err != cudaSuccess)
    {
        std::cerr << msg << ": " << cudaGetErrorString(err) << std::endl;
        throw std::runtime_error("CUDA failure");
    }
}

void fill_random(const GemmParams &p, HostMatrices &host, std::mt19937 &rng)
{
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const size_t aSize = static_cast<size_t>(p.M) * p.K;
    const size_t bSize = static_cast<size_t>(p.K) * p.N;
    const size_t cSize = static_cast<size_t>(p.M) * p.N;

    host.A.resize(aSize);
    host.B.resize(bSize);
    host.C.resize(cSize);
    host.Out.resize(cSize);

    for (size_t i = 0; i < aSize; ++i) host.A[i] = dist(rng);
    for (size_t i = 0; i < bSize; ++i) host.B[i] = dist(rng);
    for (size_t i = 0; i < cSize; ++i) host.C[i] = dist(rng);
}

bool verify_samples(const GemmParams &p, const HostMatrices &host, const uint samples, std::mt19937 &rng)
{
    std::uniform_int_distribution<uint> rowDist(0, p.M - 1);
    std::uniform_int_distribution<uint> colDist(0, p.N - 1);

    for (uint s = 0; s < samples; ++s)
    {
        const uint x = rowDist(rng);
        const uint y = colDist(rng);
        float expected = 0.0f;
        for (uint k = 0; k < p.K; ++k)
        {
            expected += host.A[x * p.K + k] * host.B[k * p.N + y];
        }
        expected = p.alpha * expected + p.beta * host.C[x * p.N + y];
        const float got = host.Out[x * p.N + y];
        if (std::fabs(expected - got) > 1e-2f)
        {
            std::cerr << "Mismatch at (" << x << ", " << y << "): expected "
                      << expected << " got " << got << std::endl;
            return false;
        }
    }
    return true;
}

struct KernelInfo {
    GemmLauncher launcher;
    std::string description;
};

const std::unordered_map<std::string, KernelInfo> kKernels = {
    {"gemm0", {launch_gemm_0, "cuBLAS SGEMM baseline"}},
    {"gemm1", {launch_gemm_1, "Naive tiled (coalesced C)"}},
    {"gemm2", {launch_gemm_2, "Naive tiled (swap block axes)"}},
    {"gemm3", {launch_gemm_3, "Shared memory 32x32"}},
    {"gemm4", {launch_gemm_4, "1D block tiling"}},
    {"gemm4_2", {launch_gemm_4_2, "1D block tiling (col-major write)"}},
    {"gemm5", {launch_gemm_5, "2D block-tiling"}},
    {"gemm5_2", {launch_gemm_5_2, "2D block-tiling variant"}},
    {"gemm5_origin", {launch_gemm_5_origin, "Original blog kernel"}},
    {"sgemm2d", {launch_sgemm2DWarpTiling, "Author warp-tiling"}},
    {"gemm6", {launch_gemm_6, "2D block-tiling with vectorization"}},
    {"gemm7", {launch_gemm_7, "2D warp-tiling with vectorization"}},
    {"gemm7_2", {launch_gemm_7_2, "2D warp-tiling with float2 vectorization"}},
    {"gemm7_vec", {launch_gemm_7_vec, "2D warp-tiling with shared-memory vectorization"}},
    {"sgemm_warp", {launch_sgemmWarpTiling, "Reference warp-tiling kernel"}},
    {"sgemm_vec", {launch_sgemmVectorize, "Author vectorized kernel"}},
};

void run_kernel(const std::string &name, const GemmParams &params, HostMatrices &host)
{
    auto it = kKernels.find(name);
    if (it == kKernels.end())
    {
        std::cerr << "Unknown kernel name: " << name << std::endl;
        std::cerr << "Available kernels:" << std::endl;
        for (const auto &kv : kKernels)
        {
            std::cerr << "  " << kv.first << " - " << kv.second.description << std::endl;
        }
        throw std::runtime_error("bad kernel name");
    }

    float *dA = nullptr;
    float *dB = nullptr;
    float *dC = nullptr;

    const size_t aBytes = static_cast<size_t>(params.M) * params.K * sizeof(float);
    const size_t bBytes = static_cast<size_t>(params.K) * params.N * sizeof(float);
    const size_t cBytes = static_cast<size_t>(params.M) * params.N * sizeof(float);

    cudaCheck(cudaMalloc(&dA, aBytes), "cudaMalloc A");
    cudaCheck(cudaMalloc(&dB, bBytes), "cudaMalloc B");
    cudaCheck(cudaMalloc(&dC, cBytes), "cudaMalloc C");

    cudaEvent_t start{}, afterCopy{}, stop{};
    cudaEventCreate(&start);
    cudaEventCreate(&afterCopy);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    cudaCheck(cudaMemcpy(dA, host.A.data(), aBytes, cudaMemcpyHostToDevice), "Memcpy A");
    cudaCheck(cudaMemcpy(dB, host.B.data(), bBytes, cudaMemcpyHostToDevice), "Memcpy B");
    cudaCheck(cudaMemcpy(dC, host.C.data(), cBytes, cudaMemcpyHostToDevice), "Memcpy C");
    cudaEventRecord(afterCopy);

    it->second.launcher(params, dA, dB, dC, nullptr);
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess)
    {
        std::cerr << "Kernel launch failed: " << cudaGetErrorString(launchErr) << std::endl;
        throw std::runtime_error("kernel launch failed");
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float copyMs = 0.0f;
    float kernelMs = 0.0f;
    cudaEventElapsedTime(&copyMs, start, afterCopy);
    cudaEventElapsedTime(&kernelMs, afterCopy, stop);

    cudaCheck(cudaMemcpy(host.Out.data(), dC, cBytes, cudaMemcpyDeviceToHost), "Memcpy C back");

    std::cout << "Kernel: " << name << " - " << it->second.description << std::endl;
    std::cout << "Transport: " << copyMs << " ms, Compute: " << kernelMs << " ms" << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(afterCopy);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}

int main(int argc, char **argv)
{
    std::string kernelName = DEFAULT_KERNEL; // was literal "gemm6"
    if (argc > 1)
    {
        kernelName = argv[1];
    }

    GemmParams params{MM, MN, MK, ALPHA, BETA};
    std::mt19937 rng(666778);
    HostMatrices host;
    fill_random(params, host, rng);

    try
    {
        run_kernel(kernelName, params, host);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    if (verify_samples(params, host, 10, rng))
    {
        std::cout << "Verification: OK" << std::endl;
    }
    else
    {
        std::cout << "Verification: FAILED" << std::endl;
        return 1;
    }

    return 0;
}
