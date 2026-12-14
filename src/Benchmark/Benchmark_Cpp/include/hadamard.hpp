#pragma once

#include <cstddef>

// Hadamard (element-wise) product: c[i] = a[i] * b[i] for 0 <= i < n.
// a, b and c are host pointers to arrays of n doubles; c is already allocated.
// GPU versions (SYCL, CUDA, StarPU) receive host pointers too: the timing then
// includes the transfers, unless you manage device memory differently.

void hadamard_sequential(const double* a, const double* b, double* c, std::size_t n);

void hadamard_openmp(const double* a, const double* b, double* c, std::size_t n);

void hadamard_tbb(const double* a, const double* b, double* c, std::size_t n);

void hadamard_sycl(const double* a, const double* b, double* c, std::size_t n);

void hadamard_cuda(const double* a, const double* b, double* c, std::size_t n);

void hadamard_starpu(const double* a, const double* b, double* c, std::size_t n);

void hadamard_starpu_init();
void hadamard_starpu_shutdown();
