#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <random>
#include <iostream>
#include <iomanip>

__global__ void gemm_1(
    const uint M, const uint N, const uint K,
    const float* A, const float* B, float* C,
    const float alpha, const float beta) {
    // C[M * K] = alpha * A[M * N] * B[N * K] + beta * C[M * K]
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < M && y < N) {
        float temp = 0.0;
        for (uint i = 0; i < K; ++i) {
            temp += A[K * x + i] * B[N * i + y];
        }
        C[N * x + y] = alpha * temp + beta * C[N * x + y];
    }
}

const int SIZE = 4096;
const int BLSIZE = 32; // 32 * 32 = 1024
std::mt19937 rnd(666778);
std::uniform_real_distribution<float> dis(-1.0, 1.0);

bool judge(const uint M, const uint N, const uint K, 
    const float* h_A, const float* h_B, const float* h_C,
    const float* ans_C, const float alpha, const float beta) {
    uint x = rnd() % M;
    uint y = rnd() % N;
    float temp = 0.0;
    for (uint i = 0; i < K; ++i) {
        temp += h_A[x * K + i] * h_B[i * N + y];
    }
    return fabs(alpha * temp + beta * h_C[x * N + y] - ans_C[x * N + y]) < 1e-2;
}
bool judges(const uint M, const uint N, const uint K, 
    const float* h_A, const float* h_B, const float* h_C, 
    const float* ans_C, const float alpha, const float beta, const uint cnt) {
    for (uint i = 0; i < cnt; ++i) {
        if (!judge(M, N, K, h_A, h_B, h_C, ans_C, alpha, beta)) {
            return false;
        }
    }
    return true;
}
void printMatrix(int M, int N, float* matrix) {
    std::cout << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    for (uint i = 0; i < M; ++i) {
        for (uint j = 0; j < N; ++j) {
            std::cout << std::setw(6) << matrix[i * M + j];
        }
        std::cout << std::endl;
    }
}

float MyImp(const uint M, const uint N, const uint K,
    const float* h_A, const float* h_B, const float* h_C,
    float* ans_C, const float alpha, const float beta) {
    
    printf("My implementation:\n");
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    cudaEvent_t start, mid, stop; // record time
    cudaEventCreate(&start);
    cudaEventCreate(&mid);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    // transport
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, M * N * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(mid); // insert flag

    // calc
    dim3 block(BLSIZE, BLSIZE);
    dim3 grid((M + BLSIZE - 1) / BLSIZE, (N + BLSIZE - 1) / BLSIZE);
    gemm_1<<<grid, block>>>(M, N, K,
        d_A, d_B, d_C, alpha, beta);
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // wait stop flag happen

    
    float time1, time2;
    cudaEventElapsedTime(&time1, start, mid);
    cudaEventElapsedTime(&time2, mid, stop);

    printf("Transport time: %.2f (ms)\nCalculation time: %.2f (ms)\n", time1, time2);
    
    // trans back
    cudaMemcpy(ans_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // judge
    // printMatrix(M, N, ans_C);
    printf(judges(M, N, K, h_A, h_B, h_C, ans_C, alpha, beta, 10) ? "GOOD\n" : "BAD\n");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    printf("End of MyImp...\n");
    return time2;
}

float Official(const uint M, const uint N, const uint K,
    const float* h_A, const float* h_B, const float* h_C,
    float* ans_C, const float alpha, const float beta) {

    printf("Official Implementation:\n");
    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));

    cudaEvent_t start, mid, stop; // record time
    cudaEventCreate(&start);
    cudaEventCreate(&mid);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    // transport
    cudaMemcpy(d_A, h_A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_C, h_C, M * N * sizeof(float), cudaMemcpyHostToDevice);

    cudaEventRecord(mid); // insert flag
    
    // calc
    cublasHandle_t handle;

    
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("cuBLAS initialization failed: %d\n", status);
        return -1.0;
    }

    // printf("Start...\n");

    cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        d_B, N,
        d_A, K,
        &beta,
        d_C, N
    );

    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // wait stop flag happen

    printf("Done.\n");
    
    float time1, time2;
    cudaEventElapsedTime(&time1, start, mid);
    cudaEventElapsedTime(&time2, mid, stop);

    printf("Transport time: %.2f (ms)\nCalculation time: %.2f (ms)\n", time1, time2);
    
    // trans back
    cudaMemcpy(ans_C, d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // judge
    // printMatrix(M, N, ans_C);
    printf(judges(M, N, K, h_A, h_B, h_C, ans_C, alpha, beta, 10) ? "GOOD\n" : "BAD\n");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cublasDestroy(handle);
    return time2;
}

int main() {

    // malloc on host
    float *h_A, *h_B, *h_C, *ans_C;
    float alpha = 0.4f, beta = 0.6f;
    h_A = (float*)malloc(SIZE * SIZE * sizeof(float));
    h_B = (float*)malloc(SIZE * SIZE * sizeof(float));
    h_C = (float*)malloc(SIZE * SIZE * sizeof(float));
    ans_C = (float*)malloc(SIZE * SIZE * sizeof(float));

    // init
    for (int i = 0; i < SIZE * SIZE; ++i) {
        h_A[i] = dis(rnd);
        h_B[i] = dis(rnd);
        h_C[i] = dis(rnd);
    }
    
    // float time1 = MyImp(SIZE, SIZE, SIZE, h_A, h_B, h_C, ans_C, alpha, beta);
    float time2 = Official(SIZE, SIZE, SIZE, h_A, h_B, h_C, ans_C, alpha, beta);

    free(h_A);
    free(h_B);
    free(h_C);
    free(ans_C);

    // printf("Achieve %.2f %%\n", (time2 / time1) * 100.0);

    return 0;
}
