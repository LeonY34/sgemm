#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>

int main() {
    // 检查 CUDA 设备
    int deviceCount;
    cudaError_t cudaStatus = cudaGetDeviceCount(&deviceCount);
    
    if (cudaStatus != cudaSuccess) {
        printf("cudaGetDeviceCount failed: %s\n", cudaGetErrorString(cudaStatus));
        return -1;
    }
    
    printf("Found %d CUDA devices\n", deviceCount);
    
    if (deviceCount == 0) {
        printf("No CUDA-capable devices found!\n");
        return -1;
    }
    
    // 检查每个设备
    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("Device %d: %s\n", i, prop.name);
        printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("  Global Memory: %.2f GB\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }
    
    // 尝试设置设备
    cudaStatus = cudaSetDevice(0);
    if (cudaStatus != cudaSuccess) {
        printf("cudaSetDevice failed: %s\n", cudaGetErrorString(cudaStatus));
        return -1;
    }
    
    // 尝试创建 cuBLAS handle
    printf("Attempting to create cuBLAS handle...\n");
    cublasHandle_t handle;
    cublasStatus_t cublasStat = cublasCreate(&handle);
    
    if (cublasStat != CUBLAS_STATUS_SUCCESS) {
        printf("cublasCreate failed with error: %d\n", cublasStat);
        
        switch(cublasStat) {
            case CUBLAS_STATUS_NOT_INITIALIZED:
                printf("Error: CUDA runtime not initialized\n");
                break;
            case CUBLAS_STATUS_ALLOC_FAILED:
                printf("Error: Resource allocation failed\n");
                break;
            case CUBLAS_STATUS_ARCH_MISMATCH:
                printf("Error: Architecture mismatch\n");
                break;
            case CUBLAS_STATUS_LICENSE_ERROR:
                printf("Error: License error\n");
                break;
            default:
                printf("Unknown cuBLAS error\n");
        }
        return -1;
    }
    
    printf("cuBLAS handle created successfully!\n");
    
    // 清理
    cublasDestroy(handle);
    
    return 0;
}