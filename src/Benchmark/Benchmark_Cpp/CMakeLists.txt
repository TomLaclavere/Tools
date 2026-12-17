cmake_minimum_required(VERSION 3.24)
project(hadamard_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Google Benchmark itself is built in Release. The optimisation level of the
# benchmarked code is set per executable below (the last -O flag wins).
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(HADAMARD_ENABLE_OPENMP "Build the OpenMP version" ON)
option(HADAMARD_ENABLE_TBB "Build the TBB version (needs oneTBB, e.g. libtbb-dev)" OFF)
option(HADAMARD_ENABLE_SYCL "Build the SYCL version (needs a SYCL compiler, e.g. icpx)" OFF)
option(HADAMARD_ENABLE_STARPU "Build the StarPU version (needs starpu-1.4)" OFF)
option(HADAMARD_ENABLE_CUDA "Build the CUDA version (needs nvcc)" OFF)
option(HADAMARD_ENABLE_STARPU_CUDA "Build the StarPU CPU + GPU version (needs STARPU and CUDA ON, StarPU built with CUDA)" OFF)

# ---------------------------------------------------------------- Google Benchmark
# Always downloaded and built from source, so that it is compiled in Release
# (distribution packages may be built without NDEBUG, which makes Google Benchmark
# print "Library was built as DEBUG")
include(FetchContent)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.10.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(benchmark)
# Release flags for Google Benchmark even if the project is configured in Debug
# (e.g. by VS Code CMake Tools): the measurement code itself must be optimised
target_compile_options(benchmark PRIVATE -O3)
target_compile_definitions(benchmark PRIVATE NDEBUG)

# ---------------------------------------------------------------- helper
# add_hadamard_benchmark(<name> [SOURCES ...] [OPTIONS ...] [DEFINITIONS ...])
# Every executable contains the benchmark harness and the sequential version
# (reference for the configuration), plus the given backend sources.
function(add_hadamard_benchmark name)
  cmake_parse_arguments(ARG "" "" "SOURCES;OPTIONS;DEFINITIONS" ${ARGN})
  add_executable(${name} bench/bench_hadamard.cpp src/hadamard_sequential.cpp ${ARG_SOURCES})
  target_include_directories(${name} PRIVATE include)
  # Options only for C++ files (nvcc does not understand them)
  target_compile_options(${name} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;${ARG_OPTIONS}>")
  target_compile_definitions(${name} PRIVATE HADAMARD_CONFIG="${name}" ${ARG_DEFINITIONS})
  target_link_libraries(${name} PRIVATE benchmark::benchmark)
endfunction()

# ---------------------------------------------------------------- compiler optimisation levels
add_hadamard_benchmark(bench_O0 OPTIONS -O0)
add_hadamard_benchmark(bench_O2 OPTIONS -O2)
add_hadamard_benchmark(bench_O3 OPTIONS -O3)
add_hadamard_benchmark(bench_O3_native OPTIONS -O3 -march=native)

# ---------------------------------------------------------------- OpenMP
if(HADAMARD_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED)
  add_hadamard_benchmark(bench_openmp
    SOURCES src/hadamard_openmp.cpp
    OPTIONS -O3 -march=native
    DEFINITIONS HADAMARD_WITH_OPENMP)
  target_link_libraries(bench_openmp PRIVATE OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------- TBB
if(HADAMARD_ENABLE_TBB)
  find_package(TBB REQUIRED)
  add_hadamard_benchmark(bench_tbb
    SOURCES src/hadamard_tbb.cpp
    OPTIONS -O3 -march=native
    DEFINITIONS HADAMARD_WITH_TBB)
  target_link_libraries(bench_tbb PRIVATE TBB::tbb)
endif()

# ---------------------------------------------------------------- SYCL
# Configure with a SYCL compiler, e.g. cmake -B build-sycl -DCMAKE_CXX_COMPILER=icpx -DHADAMARD_ENABLE_SYCL=ON
if(HADAMARD_ENABLE_SYCL)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-fsycl HADAMARD_COMPILER_HAS_FSYCL)
  if(NOT HADAMARD_COMPILER_HAS_FSYCL)
    message(FATAL_ERROR "${CMAKE_CXX_COMPILER} does not support -fsycl: use a SYCL compiler such as icpx (Intel oneAPI)")
  endif()
  add_hadamard_benchmark(bench_sycl
    SOURCES src/hadamard_sycl.cpp
    OPTIONS -O3 -fsycl
    DEFINITIONS HADAMARD_WITH_SYCL)
  target_link_options(bench_sycl PRIVATE -fsycl)
endif()

# ---------------------------------------------------------------- StarPU
if(HADAMARD_ENABLE_STARPU)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(STARPU REQUIRED IMPORTED_TARGET starpu-1.4)
  # Ubuntu's starpu-1.4.pc lists a non-existent "-I/include": drop missing dirs.
  get_target_property(_starpu_incs PkgConfig::STARPU INTERFACE_INCLUDE_DIRECTORIES)
  set(_starpu_existing_incs "")
  foreach(_dir IN LISTS _starpu_incs)
    if(IS_DIRECTORY "${_dir}")
      list(APPEND _starpu_existing_incs "${_dir}")
    endif()
  endforeach()
  set_target_properties(PkgConfig::STARPU PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_starpu_existing_incs}")
  add_hadamard_benchmark(bench_starpu
    SOURCES src/hadamard_starpu.cpp
    OPTIONS -O3 -march=native
    DEFINITIONS HADAMARD_WITH_STARPU)
  target_link_libraries(bench_starpu PRIVATE PkgConfig::STARPU)
endif()

# ---------------------------------------------------------------- CUDA
if(HADAMARD_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # architecture of the GPU of this machine
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_hadamard_benchmark(bench_cuda
    SOURCES src/hadamard_cuda.cu
    OPTIONS -O3 -march=native
    DEFINITIONS HADAMARD_WITH_CUDA)
endif()

# ---------------------------------------------------------------- StarPU CPU + GPU
# Same StarPU code, with a CUDA implementation added to the codelet
if(HADAMARD_ENABLE_STARPU_CUDA)
  if(NOT HADAMARD_ENABLE_STARPU OR NOT HADAMARD_ENABLE_CUDA)
    message(FATAL_ERROR "HADAMARD_ENABLE_STARPU_CUDA needs -DHADAMARD_ENABLE_STARPU=ON -DHADAMARD_ENABLE_CUDA=ON")
  endif()
  add_hadamard_benchmark(bench_starpu_cuda
    SOURCES src/hadamard_starpu.cpp src/hadamard_starpu_cuda.cu
    OPTIONS -O3 -march=native
    DEFINITIONS HADAMARD_WITH_STARPU HADAMARD_STARPU_WITH_CUDA)
  target_link_libraries(bench_starpu_cuda PRIVATE PkgConfig::STARPU)
endif()
