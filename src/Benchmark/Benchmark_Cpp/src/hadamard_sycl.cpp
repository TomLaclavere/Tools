#include "hadamard.hpp"

#include <sycl/sycl.hpp>

// Created once: building a queue selects the device and sets up the runtime, which is slow
static sycl::queue& get_queue()
{
    static sycl::queue q { sycl::default_selector_v };
    return q;
}

// a, b, c are host pointers: the timing includes the host <-> device copies
void hadamard_sycl(const double* a, const double* b, double* c, std::size_t n)
{
    sycl::queue& q = get_queue();

    // Device memory (USM: plain pointers, like cudaMalloc)
    double* d_a = sycl::malloc_device<double>(n, q);
    double* d_b = sycl::malloc_device<double>(n, q);
    double* d_c = sycl::malloc_device<double>(n, q);

    q.memcpy(d_a, a, n * sizeof(double));
    q.memcpy(d_b, b, n * sizeof(double));
    q.wait();

    // One work-item per element
    q.parallel_for(sycl::range<1> { n }, [=](sycl::id<1> idx) { d_c[idx] = d_a[idx] * d_b[idx]; }).wait();

    q.memcpy(c, d_c, n * sizeof(double)).wait();

    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_c, q);
}
