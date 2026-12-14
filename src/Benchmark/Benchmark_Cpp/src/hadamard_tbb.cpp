#include "hadamard.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

void hadamard_tbb(const double* a, const double* b, double* c, std::size_t n)
{
    tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n),
                      [&](const tbb::blocked_range<std::size_t>& r)
                      {
#pragma GCC ivdep
                          for (std::size_t idx = r.begin(); idx != r.end(); ++idx)
                              c[idx] = a[idx] * b[idx];
                      });
}
