// Benchmark harness for the Hadamard product c = a * b (element-wise).
//
// Each executable registers the sequential version, plus the backend it was
// built for (see CMakeLists.txt). For every size n:
//   - a and b are filled with random numbers (fixed seed), c is allocated;
//   - the kernel is timed by Google Benchmark (wall-clock time, so that
//     multi-threaded and GPU versions are measured correctly);
//   - the result is checked against the standard library, outside the timing.

#include "hadamard.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <functional>
#include <random>
#include <vector>

namespace {

using Kernel = void (*)(const double*, const double*, double*, std::size_t);

void BM_Hadamard(benchmark::State& state, Kernel kernel)
{
    const auto n = static_cast<std::size_t>(state.range(0));

    std::vector<double>                    a(n), b(n), c(n, 0.0);
    std::mt19937_64                        rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::generate(a.begin(), a.end(), [&] { return dist(rng); });
    std::generate(b.begin(), b.end(), [&] { return dist(rng); });

    for (auto _ : state)
    {
        kernel(a.data(), b.data(), c.data(), n);
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    // Reported as items/s and bytes/s: 2 arrays read and 1 written per element
    const auto iterations = static_cast<int64_t>(state.iterations());
    state.SetItemsProcessed(iterations * static_cast<int64_t>(n));
    state.SetBytesProcessed(iterations * static_cast<int64_t>(3 * n * sizeof(double)));

    std::vector<double> expected(n);
    std::transform(a.begin(), a.end(), b.begin(), expected.begin(), std::multiplies<>());
    if (c != expected)
    {
        state.SkipWithError("wrong result: c != a * b");
    }
}

void register_kernel(const char* name, Kernel kernel)
{
    // Sizes 2^10 to 2^26 (8 KB to 512 MB per array), from L1 cache to main memory
    benchmark::RegisterBenchmark(name, BM_Hadamard, kernel)
        ->RangeMultiplier(4)
        ->Range(1 << 10, 1 << 26)
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

} // namespace

int main(int argc, char** argv)
{
    register_kernel("sequential", hadamard_sequential);
#ifdef HADAMARD_WITH_OPENMP
    register_kernel("openmp", hadamard_openmp);
#endif
#ifdef HADAMARD_WITH_TBB
    register_kernel("tbb", hadamard_tbb);
#endif
#ifdef HADAMARD_WITH_SYCL
    register_kernel("sycl", hadamard_sycl);
#endif
#ifdef HADAMARD_WITH_CUDA
    register_kernel("cuda", hadamard_cuda);
#endif
#ifdef HADAMARD_WITH_STARPU
    hadamard_starpu_init();
    register_kernel("starpu", hadamard_starpu);
#endif

    // Name of the build configuration (e.g. bench_O3_native), saved in the JSON output
    benchmark::AddCustomContext("config", HADAMARD_CONFIG);

    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv))
    {
        return 1;
    }
    benchmark::RunSpecifiedBenchmarks();
    benchmark::Shutdown();

#ifdef HADAMARD_WITH_STARPU
    hadamard_starpu_shutdown();
#endif
    return 0;
}
