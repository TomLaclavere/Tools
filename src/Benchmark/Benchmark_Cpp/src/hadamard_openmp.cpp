#include "hadamard.hpp"

void hadamard_openmp(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ c,
                     std::size_t n)
{
#pragma omp parallel for simd
    for (std::size_t idx = 0; idx < n; idx++)
        c[idx] = a[idx] * b[idx];
}
