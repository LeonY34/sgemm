#include <iostream>
#include <cuda_runtime.h>

int main() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for (int i = 0; i < deviceCount; ++i) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        std::cout << "GPU " << i << ": " << prop.name << std::endl;
        std::cout << "  Shared memory per block: " << prop.sharedMemPerBlock / 1024.0 << " KB" << std::endl;
        std::cout << "  Registers per block: " << prop.regsPerBlock << std::endl;
        std::cout << "  Warp size: " << prop.warpSize << std::endl;
    }
    return 0;
}
/*
GPU 0: NVIDIA GeForce RTX 5090
  Shared memory per block: 48 KB
  Registers per block: 65536
  Warp size: 32
GPU 1: NVIDIA GeForce RTX 5090
  Shared memory per block: 48 KB
  Registers per block: 65536
  Warp size: 32
*/