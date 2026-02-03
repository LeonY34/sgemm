#include <cublas_v2.h>
#include <stdio.h>

int main() {
    cublasHandle_t handle;
    cublasStatus_t stat = cublasCreate(&handle);
    printf("cublasCreate status = %d\n", stat);
    return 0;
}