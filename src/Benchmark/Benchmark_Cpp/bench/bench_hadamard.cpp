// Benchmark harness for the Hadamard product c = a * b (element-wise).
//
// The executables without a backend (bench_O0 ... bench_O3_native) measure the
// sequential version: it is the single sequential reference. The other executables
// only measure their backend (see CMakeLists.txt). For every size n:
//   - a and b are filled with random numbers (fixed seed), c is allocated;
//   - the kernel is timed by Google Benchmark (wall-clock time, so that
//     multi-threaded and GPU versions are measured correctly);
//   - the result is checked against the standard library, outside the timing.

#include "hadamard.hpp"

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#if defined(HADAMARD_WITH_OPENMP) || defined(HADAMARD_WITH_TBB) || defined(HADAMARD_WITH_SYCL) || \
    defined(HADAMARD_WITH_CUDA) || defined(HADAMARD_WITH_STARPU)
#define HADAMARD_HAS_BACKEND
#endif

namespace {

using Kernel = void (*)(const double*, const double*, double*, std::size_t);

// Device-resident version: see hadamard.hpp
struct Resident
{
    void (*setup)(const double*, const double*, std::size_t);
    void (*run)(std::size_t);
    void (*download)(double*, std::size_t);
    void (*teardown)();
};

struct Data
{
    std::vector<double> a, b, c;
};

Data make_data(std::size_t n)
{
    Data            d { std::vector<double>(n), std::vector<double>(n), std::vector<double>(n, 0.0) };
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::generate(d.a.begin(), d.a.end(), [&] { return dist(rng); });
    std::generate(d.b.begin(), d.b.end(), [&] { return dist(rng); });
    return d;
}

// Counters (items/s and bytes/s: 2 arrays read and 1 written per element) and result check
void finish(benchmark::State& state, const Data& d, std::size_t n)
{
    const auto iterations = static_cast<int64_t>(state.iterations());
    state.SetItemsProcessed(iterations * static_cast<int64_t>(n));
    state.SetBytesProcessed(iterations * static_cast<int64_t>(3 * n * sizeof(double)));

    std::vector<double> expected(n);
    std::transform(d.a.begin(), d.a.end(), d.b.begin(), expected.begin(), std::multiplies<>());
    if (d.c != expected)
    {
        state.SkipWithError("wrong result: c != a * b");
    }
}

void BM_Hadamard(benchmark::State& state, Kernel kernel)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    Data       d = make_data(n);

    for (auto _ : state)
    {
        kernel(d.a.data(), d.b.data(), d.c.data(), n);
        benchmark::DoNotOptimize(d.c.data());
        benchmark::ClobberMemory();
    }
    finish(state, d, n);
}

#if defined(HADAMARD_WITH_SYCL) || defined(HADAMARD_WITH_CUDA)
void BM_HadamardResident(benchmark::State& state, Resident r)
{
    const auto n = static_cast<std::size_t>(state.range(0));
    Data       d = make_data(n);

    r.setup(d.a.data(), d.b.data(), n);
    for (auto _ : state)
    {
        r.run(n); // returns once the kernel has finished
    }
    r.download(d.c.data(), n);
    r.teardown();
    finish(state, d, n);
}
#endif

// Largest size: 2^HADAMARD_MAX_LOG2 elements (default 26). Lower it for a quick test or a
// machine with little memory, e.g. HADAMARD_MAX_LOG2=20.
int max_log2()
{
    const char* value = std::getenv("HADAMARD_MAX_LOG2");
    return value ? std::atoi(value) : 26;
}

template <typename Function, typename Arg>
void register_bench(const char* name, Function function, Arg arg)
{
    // Sizes 2^10 to 2^26 (8 KB to 512 MB per array), from L1 cache to main memory.
    // Factor 2 between sizes, to see the transitions between cache levels.
    benchmark::RegisterBenchmark(name, function, arg)
        ->RangeMultiplier(2)
        ->Range(1 << 10, int64_t { 1 } << max_log2())
        ->UseRealTime()
        ->Unit(benchmark::kMicrosecond);
}

} // namespace

int main(int argc, char** argv)
{
#ifndef HADAMARD_HAS_BACKEND
    register_bench("sequential", BM_Hadamard, hadamard_sequential);
#endif
#ifdef HADAMARD_WITH_OPENMP
    register_bench("openmp", BM_Hadamard, hadamard_openmp);
#endif
#ifdef HADAMARD_WITH_TBB
    register_bench("tbb", BM_Hadamard, hadamard_tbb);
#endif
#ifdef HADAMARD_WITH_SYCL
    // Creates the SYCL queue now (device selection), and records the device in the JSON output
    benchmark::AddCustomContext("sycl_device", hadamard_sycl_device_name());
    register_bench("sycl", BM_Hadamard, hadamard_sycl);
    register_bench("sycl_resident", BM_HadamardResident,
                   Resident { hadamard_sycl_resident_setup, hadamard_sycl_resident_run,
                              hadamard_sycl_resident_download, hadamard_sycl_resident_teardown });
#endif
#ifdef HADAMARD_WITH_CUDA
    register_bench("cuda", BM_Hadamard, hadamard_cuda);
    register_bench("cuda_resident", BM_HadamardResident,
                   Resident { hadamard_cuda_resident_setup, hadamard_cuda_resident_run,
                              hadamard_cuda_resident_download, hadamard_cuda_resident_teardown });
#endif
#ifdef HADAMARD_WITH_STARPU
    hadamard_starpu_init();
    register_bench("starpu", BM_Hadamard, hadamard_starpu);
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
