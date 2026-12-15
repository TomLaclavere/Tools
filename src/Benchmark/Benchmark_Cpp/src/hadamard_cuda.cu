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

// Launch with 256 threads per block, enough blocks to cover n (asynchronous)
static void launch(const double* d_a, const double* d_b, double* d_c, std::size_t n)
{
    const unsigned threads = 256;
    const unsigned blocks  = static_cast<unsigned>((n + threads - 1) / threads);
    hadamard_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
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

    launch(d_a, d_b, d_c, n);

    // Waits for the kernel to finish, then copies the result back
    CUDA_CHECK(cudaMemcpy(c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
}

// ---------------------------------------------------------------- resident version
// The arrays stay on the GPU between calls: only the kernel is timed.
static double* r_a = nullptr;
static double* r_b = nullptr;
static double* r_c = nullptr;

void hadamard_cuda_resident_setup(const double* a, const double* b, std::size_t n)
{
    const std::size_t bytes = n * sizeof(double);
    CUDA_CHECK(cudaMalloc(&r_a, bytes));
    CUDA_CHECK(cudaMalloc(&r_b, bytes));
    CUDA_CHECK(cudaMalloc(&r_c, bytes));
    CUDA_CHECK(cudaMemcpy(r_a, a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(r_b, b, bytes, cudaMemcpyHostToDevice));
}

void hadamard_cuda_resident_run(std::size_t n)
{
    launch(r_a, r_b, r_c, n);
    // The launch is asynchronous: wait, so that the timing includes the kernel itself
    CUDA_CHECK(cudaDeviceSynchronize());
}

void hadamard_cuda_resident_download(double* c, std::size_t n)
{
    CUDA_CHECK(cudaMemcpy(c, r_c, n * sizeof(double), cudaMemcpyDeviceToHost));
}

void hadamard_cuda_resident_teardown()
{
    CUDA_CHECK(cudaFree(r_a));
    CUDA_CHECK(cudaFree(r_b));
    CUDA_CHECK(cudaFree(r_c));
    r_a = r_b = r_c = nullptr;
}
