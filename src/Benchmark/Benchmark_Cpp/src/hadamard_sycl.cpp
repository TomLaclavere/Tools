#include "hadamard.hpp"

#include <string>
#include <sycl/sycl.hpp>

// Created once: building a queue selects the device and sets up the runtime, which is slow
static sycl::queue& get_queue()
{
    static sycl::queue q { sycl::default_selector_v };
    return q;
}

const char* hadamard_sycl_device_name()
{
    static const std::string name = []
    {
        const sycl::device device = get_queue().get_device();
        return device.get_info<sycl::info::device::name>() + " (" +
               device.get_platform().get_info<sycl::info::platform::name>() + ")";
    }();
    return name.c_str();
}

// a, b, c are host pointers: the timing includes the host <-> device copies
void hadamard_sycl(const double* a, const double* b, double* c, std::size_t n)
{
    sycl::queue& q = get_queue();

    // Device memory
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

// ---------------------------------------------------------------- resident version
// The arrays stay on the device between calls: only the kernel is timed.
static double* r_a = nullptr;
static double* r_b = nullptr;
static double* r_c = nullptr;

void hadamard_sycl_resident_setup(const double* a, const double* b, std::size_t n)
{
    sycl::queue& q = get_queue();
    r_a            = sycl::malloc_device<double>(n, q);
    r_b            = sycl::malloc_device<double>(n, q);
    r_c            = sycl::malloc_device<double>(n, q);
    q.memcpy(r_a, a, n * sizeof(double));
    q.memcpy(r_b, b, n * sizeof(double));
    q.wait();
}

void hadamard_sycl_resident_run(std::size_t n)
{
    // A kernel cannot use global variables: copy the pointers into locals captured by value
    const double* d_a = r_a;
    const double* d_b = r_b;
    double*       d_c = r_c;
    get_queue()
        .parallel_for(sycl::range<1> { n }, [=](sycl::id<1> idx) { d_c[idx] = d_a[idx] * d_b[idx]; })
        .wait();
}

void hadamard_sycl_resident_download(double* c, std::size_t n)
{
    get_queue().memcpy(c, r_c, n * sizeof(double)).wait();
}

void hadamard_sycl_resident_teardown()
{
    sycl::queue& q = get_queue();
    sycl::free(r_a, q);
    sycl::free(r_b, q);
    sycl::free(r_c, q);
    r_a = r_b = r_c = nullptr;
}
