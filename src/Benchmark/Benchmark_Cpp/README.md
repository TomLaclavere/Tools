# C++ benchmark: Hadamard product

Element-wise product of two vectors, `c[i] = a[i] * b[i]` (double precision), compared across
compiler optimisation levels and parallel backends:

| Executable | Backend | Flags |
|---|---|---|
| `bench_O0`, `bench_O2`, `bench_O3` | sequential | `-O0`, `-O2`, `-O3` |
| `bench_O3_native` | sequential | `-O3 -march=native` (SIMD instructions of this CPU) |
| `bench_openmp` | sequential + OpenMP | `-O3 -march=native -fopenmp` |
| `bench_tbb` | sequential + TBB | `-O3 -march=native`, oneTBB |
| `bench_sycl` | sequential + SYCL | `-O3 -fsycl` (SYCL compiler, e.g. `icpx`) |
| `bench_starpu` | sequential + StarPU | `-O3 -march=native`, StarPU 1.4 |
| `bench_cuda` | sequential + CUDA | `-O3 -march=native`, `nvcc` |

Every executable also runs the sequential version, as a reference for its configuration.
Sizes go from 2^10 to 2^26 elements (8 KB to 512 MB per array): from L1 cache to main memory.

## Layout

```
include/hadamard.hpp        signatures of all versions
src/hadamard_<backend>.*    implementations
bench/bench_hadamard.cpp    Google Benchmark harness: data, timing, bandwidth, result check
CMakeLists.txt              one executable per configuration
run_benchmarks.sh           runs all executables of a build directory -> results/<exe>.json
plot_results.py             results/*.json + NumPy reference -> CSV and figure
```

The harness checks every result against `std::transform(..., std::multiplies<>())`: a wrong
implementation is reported as `ERROR OCCURRED: 'wrong result: c != a * b'` and left out of the plot.

## Installation

Only what you need: the CPU versions need a compiler and CMake; TBB, SYCL, StarPU and CUDA
are optional. Google Benchmark does not need to be installed: CMake downloads it and builds it in Release.
Tested: Ubuntu CPU builds (compiler, CMake, OpenMP, TBB, StarPU) and Arch Linux, all backends.
The Fedora and macOS commands follow the official package names but were not tested.

| Package | Ubuntu / Debian | Fedora | Arch Linux | macOS (Homebrew) |
|---|---|---|---|---|
| Compiler, make | `build-essential` | `gcc-c++ make` | `base-devel` | `xcode-select --install` |
| CMake >= 3.24, pkg-config | `cmake pkg-config` | `cmake pkgconf-pkg-config` | `cmake pkgconf` | `cmake pkgconf` |
| OpenMP | included in GCC | included in GCC | included in GCC | `libomp` (see below) |
| TBB | `libtbb-dev` | `tbb-devel` | `onetbb` | `tbb` |
| StarPU 1.4 | `libstarpu-dev` | `starpu-devel` | build from source (see below) | build from source |
| CUDA | NVIDIA repository (see below) | NVIDIA repository | `cuda` | not available |
| SYCL (Intel oneAPI `icpx`) | Intel repository (see below) | Intel repository | `intel-oneapi-dpcpp-cpp` | not available |

### Ubuntu / Debian

```bash
sudo apt install build-essential cmake pkg-config libtbb-dev libstarpu-dev
```

### Fedora

```bash
sudo dnf install gcc-c++ make cmake pkgconf-pkg-config tbb-devel starpu-devel
```

### Arch Linux

```bash
sudo pacman -S --needed base-devel cmake pkgconf onetbb
sudo pacman -S cuda                   # CUDA, installed in /opt/cuda
sudo pacman -S intel-oneapi-dpcpp-cpp # SYCL (icpx), or intel-oneapi-toolkit for all of oneAPI
```

`nvcc` is added to the `PATH` by `/etc/profile.d/cuda.sh`: open a new login shell after installing
`cuda`. If `nvcc` refuses your GCC, pass a supported one with `-DCMAKE_CUDA_HOST_COMPILER=...`
as shown in the CUDA section below (CUDA 13.5 accepts GCC 16).

StarPU: the AUR package `starpu` is version 1.3 and out of date, but this project needs 1.4.
Build it from source (archive `starpu-1.4.x.tar.gz` from <https://files.inria.fr/starpu/>):

```bash
tar xf starpu-1.4.*.tar.gz && cd starpu-1.4.*/
./configure --prefix=/usr/local \
    --disable-cuda --disable-opencl --disable-mpi --disable-fortran \
    --disable-build-examples --disable-build-tests --disable-build-doc
make -j $(nproc)
sudo make install

# /usr/local/lib is neither in the ld.so path nor in the pkg-config path on Arch
echo /usr/local/lib | sudo tee /etc/ld.so.conf.d/usr-local.conf
sudo ldconfig
export PKG_CONFIG_PATH=/usr/local/lib/pkgconfig   # add it to ~/.bashrc / ~/.zshrc
pkg-config --modversion starpu-1.4                # must print 1.4.x
```

Keep the prefix under `/usr`: `CMakeLists.txt` drops the StarPU include directories that do not
start with `/usr` (workaround for Ubuntu's `.pc` file).

### macOS

```bash
xcode-select --install
brew install cmake pkgconf tbb libomp
# Apple clang does not ship OpenMP: point CMake to Homebrew's libomp
cmake -B build -DOpenMP_ROOT=$(brew --prefix libomp)
```

StarPU: build from source (<https://starpu.gitlabpages.inria.fr/>). CUDA and Intel oneAPI do not
support macOS: the CUDA and SYCL versions cannot be built there.

### Windows

The CMake flags (`-O0`, `-march=native`, `-Wall`...) are GCC / Clang flags: use WSL2
(`wsl --install -d Ubuntu`), then follow the Ubuntu instructions inside WSL.
CUDA works in WSL2 with the NVIDIA Windows driver and the "WSL-Ubuntu" CUDA toolkit.

### CUDA

Install the CUDA toolkit from NVIDIA: <https://developer.nvidia.com/cuda-downloads>
(choose your OS, it gives the repository commands).

The `nvidia-cuda-toolkit` package of Ubuntu works too but is older (CUDA 12.4 on Ubuntu 26.04)
and its `nvcc` refuses recent GCC versions as host compiler. In that case install an older GCC
and give it to CMake:

```bash
sudo apt install nvidia-cuda-toolkit g++-13
cmake -B build-cuda -DHADAMARD_ENABLE_CUDA=ON -DCMAKE_CUDA_HOST_COMPILER=g++-13
```

### SYCL (Intel oneAPI)

Install the oneAPI DPC++/C++ compiler (`icpx`) from Intel's repository:
<https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html>
(package `intel-oneapi-compiler-dpcpp-cpp`). It can target Intel CPUs and GPUs, including
integrated ones. Before configuring, load its environment in the terminal:

```bash
source /opt/intel/oneapi/setvars.sh
```

### Python (for plot_results.py)

The repository environment (`environment.yml` at the root) already contains NumPy, Plotly and
Kaleido. Otherwise: `pip install numpy plotly kaleido`. PNG export needs Chrome: if
`write_image` fails, run `plotly_get_chrome` once.

## Build

Requirements: see [Installation](#installation). Google Benchmark is downloaded at the first
configuration (needs internet) and always built in Release.

```bash
# CPU versions (OpenMP included, it can be disabled with -DHADAMARD_ENABLE_OPENMP=OFF)
cmake -B build
cmake --build build -j $(nproc) 

# TBB: needs oneTBB (Ubuntu: sudo apt install libtbb-dev)
cmake -B build -DHADAMARD_ENABLE_TBB=ON
cmake --build build -j $(nproc) 

# SYCL: needs a SYCL compiler, e.g. icpx from Intel oneAPI (it can target the integrated Intel GPU)
cmake -B build-sycl -DCMAKE_CXX_COMPILER=icpx -DHADAMARD_ENABLE_SYCL=ON
cmake --build build-sycl -j $(nproc) 

# StarPU: needs starpu-1.4 visible by pkg-config
cmake -B build-starpu -DHADAMARD_ENABLE_STARPU=ON
cmake --build build-starpu -j $(nproc) 

# CUDA: needs nvcc; the GPU architecture of the machine is detected (or set -DCMAKE_CUDA_ARCHITECTURES=...)
cmake -B build-cuda -DHADAMARD_ENABLE_CUDA=ON
cmake --build build-cuda -j $(nproc) 
```

## Run and plot

```bash
./run_benchmarks.sh build                    # one build directory at a time
./run_benchmarks.sh build-cuda
./run_benchmarks.sh build --benchmark_repetitions=5   # any Google Benchmark option
python plot_results.py                       # results/hadamard_summary.csv, hadamard_benchmark.html/.png
```

`plot_results.py` also times NumPy (`np.multiply(a, b, out=c)`) on the same sizes as a reference.
With repetitions, the median of the repetitions is used.

## Results

Machine: Intel Core i7-13700F (8 P-cores + 8 E-cores, 24 threads; L2 2 MB per P-core, L3 30 MB),
31 GB RAM, NVIDIA GeForce RTX 4070 Ti (PCIe). GCC 16.2, CUDA 13.5, oneAPI `icpx` 2026.0, oneTBB 2023.2,
StarPU 1.4.12, NumPy 2.4. December 2026.

How it was run (5 repetitions, median):

```bash
# sequential-only executables (O0, O2, O3, O3_native), pinned on a P-core
taskset -c 0 build/bench_O3 --benchmark_repetitions=5 --benchmark_out=results/bench_O3.json --benchmark_out_format=json
# parallel backends (openmp, tbb, cuda, sycl, starpu): all cores
STARPU_NCPU=15 ./run_benchmarks.sh build-starpu --benchmark_repetitions=5
```

The sequential executables are pinned on a P-core: unpinned, the scheduler can put the process on
an E-core (30 to 50% slower), which gave a fake 5x difference between `-O2` and `-O3` in a first run.

![](hadamard_benchmark.png)

Time per product (microseconds); bandwidth = 24 bytes per element / time:

| n (size of one array) | 2^10 (8 KB) | 2^14 (128 KB) | 2^18 (2 MB) | 2^20 (8 MB) | 2^22 (32 MB) | 2^26 (512 MB) | Bandwidth at 2^26 |
|---|---|---|---|---|---|---|---|
| sequential `-O0` | 1.00 | 13.9 | 227 | 1907 | 4283 | 68979 | 23 GB/s |
| sequential `-O2` | 0.11 | 2.39 | 94 | 1790 | 2825 | 47975 | 34 GB/s |
| sequential `-O3` | 0.11 | 2.84 | 96 | 1788 | 2899 | 48084 | 34 GB/s |
| sequential `-O3 -march=native` | 0.06 | 2.83 | 93 | 1016 | 2924 | 49615 | 32 GB/s |
| OpenMP | 14.5 | 14.9 | 24.5 | 110 | 1165 | 23319 | 69 GB/s |
| TBB | 6.6 | 7.8 | 21.8 | 87 | 1135 | 23036 | 70 GB/s |
| StarPU (15 workers) | 91 | 90 | 91 | 202 | 1099 | 21929 | 73 GB/s |
| SYCL (on the CPU, OpenCL) | 77 | 138 | 1425 | 3001 | 7604 | 97266 | 17 GB/s |
| CUDA (with transfers) | 64 | 99 | 589 | 1834 | 7615 | 118833 | 14 GB/s |
| NumPy `np.multiply(out=c)` | 0.68 | 5.0 | 99 | 431 | 2863 | 49632 | 33 GB/s |

All results were checked against `std::transform`: no implementation gave a wrong result.

### Conclusions

- Compiler: `-O2` is up to 9x faster than `-O0` in L1 cache, 2.4x in L2, 1.4x in main memory.
  `-O2` and `-O3` are equal: GCC already vectorizes this loop at `-O2`. `-march=native` (AVX2) gives
  2x on the smallest size (in L1) and 1.8x at 2^20 (in L3), nothing in main memory.
- Memory bandwidth is the limit: from 2^22 elements (96 MB for the 3 arrays, more than the L3) every
  CPU version falls to ~33 GB/s with one thread, ~70 GB/s with all threads. Multi-threading only
  doubles the speed there, while it reaches 290 GB/s (TBB) when the data fits in the caches of all cores.
- Parallel overhead: each call costs ~7 us with TBB, ~15 us with OpenMP and ~90 us with StarPU
  (task submission, data registration and partitioning). TBB beats the sequential version from
  2^16 elements, OpenMP from 2^18, StarPU from 2^20 (equal at 2^18). Below, stay sequential.
- StarPU workers busy-wait on 15 cores during the whole run: in the same executable, the
  sequential version is 3x slower (`bench_starpu/sequential` in the plot). Compare it with the other
  executables, not with its own sequential reference.
- CUDA is slower than one CPU core at every size: each call allocates GPU memory and copies 3 arrays over
  PCIe, which gives ~14 GB/s, below one CPU core. A GPU only pays off when the data stays on the GPU
  between calls, or when the computation per byte is much larger than one multiplication.
- SYCL runs on the CPU here (the i7-13700F has no integrated GPU, and no SYCL plugin for NVIDIA GPUs is
  installed): `malloc_device` + copies + kernel launch cost ~77 us per call and it stays below the
  sequential version. To run it on the RTX 4070 Ti, install Codeplay's "oneAPI for NVIDIA GPUs" plugin.
- NumPy is as fast as C in main memory, and 2.4x faster than the best sequential C at 2^20 (in L3). Probably because NumPy
  asks for huge pages for large arrays (fewer TLB misses); not verified.

## Formatting

C++ / CUDA files follow the `.clang-format` file at the root of the repository. They are formatted
automatically at each commit by pre-commit (`pre-commit install` once), or by hand with
`clang-format -i <file>`. VS Code's C/C++ extension also uses this file ("Format Document").

## Notes

- The Hadamard product does 1 multiplication per 24 bytes moved: it is limited by memory bandwidth,
  not by computation. Expect speed-ups from SIMD / threads mostly while the arrays fit in cache;
  the bandwidth plot shows it.
- GPU versions receive host pointers: as written, the timing includes host <-> device transfers.
- Timings are wall-clock (`UseRealTime`), so multi-threaded and GPU versions are measured correctly.
- For stable results: close other programs, plug in the laptop, and use `--benchmark_repetitions`.
  Google Benchmark warns about CPU frequency scaling and ASLR, which add noise.
- StarPU: `starpu_init` can hang because hwloc's `gl` plugin waits on the X11 display.
  `run_benchmarks.sh` sets `HWLOC_COMPONENTS=-gl`; set it yourself when running `bench_starpu` directly.
- StarPU workers busy-wait on their core, and the thread that submits the tasks needs one too:
  use one worker less than the number of cores, e.g. `STARPU_NCPU=7` on 8 cores.
