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
Only the Ubuntu CPU builds (compiler, CMake, OpenMP, TBB, StarPU) have been tested; the SYCL and CUDA
versions are written but were never compiled, and the other commands follow
the official package names but were not tested here.

| Package | Ubuntu / Debian | Fedora | Arch Linux | macOS (Homebrew) |
|---|---|---|---|---|
| Compiler, make | `build-essential` | `gcc-c++ make` | `base-devel` | `xcode-select --install` |
| CMake >= 3.24, pkg-config | `cmake pkg-config` | `cmake pkgconf-pkg-config` | `cmake pkgconf` | `cmake pkgconf` |
| OpenMP | included in GCC | included in GCC | included in GCC | `libomp` (see below) |
| TBB | `libtbb-dev` | `tbb-devel` | `onetbb` | `tbb` |
| StarPU 1.4 | `libstarpu-dev` | `starpu-devel` | `starpu` (AUR) | build from source |
| CUDA | NVIDIA repository (see below) | NVIDIA repository | `cuda` | not available |
| SYCL (Intel oneAPI `icpx`) | Intel repository (see below) | Intel repository | `intel-oneapi-basekit` | not available |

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
yay -S starpu                       # StarPU is in the AUR (any AUR helper, or makepkg)
sudo pacman -S cuda                 # CUDA, installed in /opt/cuda
sudo pacman -S intel-oneapi-basekit # SYCL (icpx); check the name with: pacman -Ss oneapi
```

The `cuda` package installs a GCC version supported by `nvcc`; if `nvcc` refuses your GCC, pass it
with `-DCMAKE_CUDA_HOST_COMPILER=...` as shown in the CUDA section below.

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
