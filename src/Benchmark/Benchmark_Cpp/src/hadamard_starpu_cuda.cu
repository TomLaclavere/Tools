#include <starpu.h>

#ifndef STARPU_USE_CUDA
#error "StarPU was built without CUDA: rebuild it with CUDA support"
#endif

__global__ static void hadamard_starpu_kernel(const double* __restrict__ a, const double* __restrict__ b,
                                              double* __restrict__ c, std::size_t n)
{
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
        c[idx] = a[idx] * b[idx];
}

void hadamard_cuda(void* buffers[], void* cl_arg)
{
    (void)cl_arg;
    const double* a = reinterpret_cast<const double*>(STARPU_VECTOR_GET_PTR(buffers[0]));
    const double* b = reinterpret_cast<const double*>(STARPU_VECTOR_GET_PTR(buffers[1]));
    double*       c = reinterpret_cast<double*>(STARPU_VECTOR_GET_PTR(buffers[2]));
    std::size_t   n = STARPU_VECTOR_GET_NX(buffers[0]);

    const unsigned threads = 256;
    const unsigned blocks  = static_cast<unsigned>((n + threads - 1) / threads);

    hadamard_starpu_kernel<<<blocks, threads, 0, starpu_cuda_get_local_stream()>>>(a, b, c, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        STARPU_CUDA_REPORT_ERROR(err);
}
