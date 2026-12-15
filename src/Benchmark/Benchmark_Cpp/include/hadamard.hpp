#pragma once

#include <cstddef>

// Hadamard (element-wise) product: c[i] = a[i] * b[i] for 0 <= i < n.
// a, b and c are host pointers to arrays of n doubles; c is already allocated.
// GPU versions (SYCL, CUDA, StarPU) receive host pointers too: the timing then
// includes the allocations and the host <-> device transfers.

void hadamard_sequential(const double* a, const double* b, double* c, std::size_t n);

void hadamard_openmp(const double* a, const double* b, double* c, std::size_t n);

void hadamard_tbb(const double* a, const double* b, double* c, std::size_t n);

void hadamard_sycl(const double* a, const double* b, double* c, std::size_t n);

void hadamard_cuda(const double* a, const double* b, double* c, std::size_t n);

void hadamard_starpu(const double* a, const double* b, double* c, std::size_t n);

void hadamard_starpu_init();
void hadamard_starpu_shutdown();

// Resident GPU versions: the data stays on the device, only the kernel is timed.
//   setup    allocates device memory and copies a and b (not timed)
//   run      runs the kernel and waits for it (timed)
//   download copies c back to the host, for the result check (not timed)
//   teardown frees the device memory (not timed)
void hadamard_cuda_resident_setup(const double* a, const double* b, std::size_t n);
void hadamard_cuda_resident_run(std::size_t n);
void hadamard_cuda_resident_download(double* c, std::size_t n);
void hadamard_cuda_resident_teardown();

void hadamard_sycl_resident_setup(const double* a, const double* b, std::size_t n);
void hadamard_sycl_resident_run(std::size_t n);
void hadamard_sycl_resident_download(double* c, std::size_t n);
void hadamard_sycl_resident_teardown();

// Name of the device used by the SYCL versions, e.g. "NVIDIA GeForce RTX 4070 Ti (CUDA)"
const char* hadamard_sycl_device_name();
