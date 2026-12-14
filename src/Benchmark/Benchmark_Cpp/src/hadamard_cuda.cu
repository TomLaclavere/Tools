#include "hadamard.hpp"

#include <cstdio>
#include <cstdlib>

// Abort with a message if a CUDA call fails
#define CUDA_CHECK(call)                                                                                    \
    do                                                                                                      \
    {                                                                                                       \
        cudaError_t err_ = (call);                                                                          \
        if (err_ != cudaSuccess)                                                                            \
        {                                                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::abort();                                                                                   \
        }                                                                                                   \
    }                                                                                                       \
    while (0)

// One GPU thread per element
__global__ void hadamard_kernel(const double* __restrict__ a, const double* __restrict__ b,
                                double* __restrict__ c, std::size_t n)
{
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) // the last block can go past n
        c[idx] = a[idx] * b[idx];
}

// a, b, c are host pointers: the timing includes the host <-> device copies
void hadamard_cuda(const double* a, const double* b, double* c, std::size_t n)
{
    const std::size_t bytes = n * sizeof(double);

    double *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    CUDA_CHECK(cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice));

    const unsigned threads = 256;
    const unsigned blocks  = static_cast<unsigned>((n + threads - 1) / threads);
    hadamard_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    // Waits for the kernel to finish, then copies the result back
    CUDA_CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}
