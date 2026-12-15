# C++ benchmark: Hadamard product

Element-wise product of two vectors, `c[i] = a[i] * b[i]` (double precision), compared across
compiler optimisation levels and parallel backends:

| Executable | Backend | Flags |
|---|---|---|
| `bench_O0`, `bench_O2`, `bench_O3` | sequential | `-O0`, `-O2`, `-O3` |
| `bench_O3_native` | sequential | `-O3 -march=native` (SIMD instructions of this CPU) |
| `bench_openmp` | OpenMP | `-O3 -march=native -fopenmp` |
| `bench_tbb` | TBB | `-O3 -march=native`, oneTBB |
| `bench_sycl` | SYCL: `sycl` (with transfers) and `sycl_resident` | `-O3 -fsycl` (SYCL compiler, e.g. `icpx`) |
| `bench_starpu` | StarPU | `-O3 -march=native`, StarPU 1.4 |
| `bench_cuda` | CUDA: `cuda` (with transfers) and `cuda_resident` | `-O3 -march=native`, `nvcc` |
| `bench_starpu_cuda` | StarPU on CPU and GPU | as `bench_starpu`, plus a CUDA implementation of the codelet |

How each framework works and how they compare: [Docs/frameworks.md](Docs/frameworks.md).

The sequential executables (`bench_O*`) are the single sequential reference: the other executables
only measure their backend. Sizes go from 2^10 to 2^26 elements (8 KB to 512 MB per array), with a
factor 2 between sizes: from L1 cache to main memory. The largest size can be lowered without
recompiling, e.g. `HADAMARD_MAX_LOG2=20` (quick test, or a machine with little memory).

The GPU versions are measured in two ways:

- **with transfers** (`cuda`, `sycl`): each call receives host arrays, allocates device memory, copies
  `a` and `b` to the device, runs the kernel and copies `c` back. It measures the cost of one offloaded
  call, dominated by the PCIe bus.
- **resident** (`cuda_resident`, `sycl_resident`): the arrays are copied to the device once, outside the
  timing; only the kernel is timed (and waited for). It measures the GPU itself, as when data stays on
  the device across many operations.

## Layout

```
include/hadamard.hpp        signatures of all versions
src/hadamard_<backend>.*    implementations
bench/bench_hadamard.cpp    Google Benchmark harness: data, timing, bandwidth, result check
CMakeLists.txt              one executable per configuration
run_benchmarks.sh           runs the executables of a build directory (all, or those named) -> results/<machine>/<exe>.json
run_core_budget.sh          runs OpenMP, TBB and StarPU on the same core sets -> results/<machine>/<exe>_<label>.json
bench_numpy.py              NumPy reference, called by run_benchmarks.sh -> results/<machine>/numpy.json
plot_results.py             results/<machine>/*.json -> CSV and figure per machine, comparison figure
machine_name.sh             name of the results folder: $MACHINE, or the CPU model (e.g. Intel_Core_i7-13700F)
results/Intel_Core_i7-13700F/  results of the i7-13700F / RTX 4070 Ti machine
```

The harness checks every result against `std::transform(..., std::multiplies<>())`: a wrong
implementation is reported as `ERROR OCCURRED: 'wrong result: c != a * b'` and left out of the plot.

## Installation

Only what you need: the CPU versions need a compiler and CMake; TBB, SYCL, StarPU and CUDA
are optional. Google Benchmark does not need to be installed: CMake downloads it and builds it in Release.
Tested: Ubuntu CPU builds (compiler, CMake, OpenMP, TBB, StarPU) and Arch Linux, all backends, before
the December 15 changes: the resident GPU variants and `bench_starpu_cuda` have not been compiled yet.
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

Install the oneAPI DPC++/C++ compiler (`icpx`) from Intel's repository
(<https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html>).
It is not in the Ubuntu / Debian repositories: add Intel's repository first.

```bash
# Intel's signing key and the oneAPI repository
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install intel-oneapi-compiler-dpcpp-cpp
```

Before configuring or running, load its environment in the terminal (in every new terminal), then
list the devices SYCL can use:

```bash
source /opt/intel/oneapi/setvars.sh
icpx --version
sycl-ls             # e.g. [opencl:cpu] ... for the CPU
```

It can target Intel CPUs and GPUs, including integrated ones (e.g. the Arc GPU of Core Ultra
processors). For an Intel GPU, also install the GPU compute runtime (Ubuntu packages), after which
`sycl-ls` lists a `level_zero:gpu` device:

```bash
sudo apt install intel-opencl-icd libze1 libze-intel-gpu1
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

### StarPU on CPU + GPU (`bench_starpu_cuda`)

The same StarPU code, with a second implementation of the codelet
([`src/hadamard_starpu_cuda.cu`](src/hadamard_starpu_cuda.cu)): each chunk can run on a CPU core or on
the GPU, StarPU copies the chunks to the GPU and back by itself. A performance model lets the `dmda`
scheduler predict where each task finishes first.

StarPU must be built with CUDA (Ubuntu's `libstarpu-dev` is not). In the Arch Linux build above,
replace `--disable-cuda` by `--enable-cuda --with-cuda-dir=/opt/cuda`, then check that a CUDA worker
is listed:

```bash
starpu_machine_display          # must show "CUDA 0 (...)"
cmake -B build-starpu-cuda -DHADAMARD_ENABLE_STARPU=ON -DHADAMARD_ENABLE_CUDA=ON -DHADAMARD_ENABLE_STARPU_CUDA=ON
cmake --build build-starpu-cuda -j $(nproc)
```

Run it with three settings, each into its own file (`plot_results.py` names the series after the file).
Each GPU worker uses one CPU core to drive the GPU: with `n` cores, `n - 2` CPU workers + 1 GPU
worker leave one core for the main thread.

```bash
export HWLOC_COMPONENTS=-gl STARPU_SCHED=dmda
exe=build-starpu-cuda/bench_starpu_cuda
opts="--benchmark_repetitions=5 --benchmark_out_format=json"
out=results/$(./machine_name.sh)
n=$(lscpu -p=CORE | grep -v '^#' | sort -u | wc -l)   # number of physical cores

# 1. calibration: the first runs measure each task size on CPU and GPU (stored in ~/.starpu)
STARPU_NCPU=$((n - 2)) STARPU_NCUDA=1 STARPU_CALIBRATE=1 $exe

# 2. measurements
STARPU_NCPU=$((n - 1)) STARPU_NCUDA=0 $exe $opts --benchmark_out=$out/bench_starpu_cuda_cpu.json
STARPU_NCPU=0           STARPU_NCUDA=1 $exe $opts --benchmark_out=$out/bench_starpu_cuda_gpu.json
STARPU_NCPU=$((n - 2)) STARPU_NCUDA=1 $exe $opts --benchmark_out=$out/bench_starpu_cuda_both.json
```


## Run and plot

### Main procedure

```bash
# REF_CPU: core for the sequential reference (bench_O*), a P-core on a hybrid CPU (default 0)
# STARPU_NCPU: StarPU workers, by default the number of cores minus one (the main thread, which
#   submits the tasks, needs a core)
# HADAMARD_MAX_LOG2: largest size 2^HADAMARD_MAX_LOG2 (default 26), e.g. 20 for a quick test
# results go to results/<machine>/, <machine> being the CPU model (./machine_name.sh) unless
# MACHINE is set (e.g. MACHINE=my-workstation, to tell apart two machines with the same CPU)
export REF_CPU=0
./run_benchmarks.sh build --benchmark_repetitions=5          # all executables of build: bench_O*, OpenMP, TBB
# other build directories: only their backend (they also contain bench_O*, built with their compiler)
./run_benchmarks.sh build-starpu bench_starpu --benchmark_repetitions=5
./run_benchmarks.sh build-cuda bench_cuda --benchmark_repetitions=5
source /opt/intel/oneapi/setvars.sh                           # SYCL runtime
./run_benchmarks.sh build-sycl bench_sycl --benchmark_repetitions=5
python plot_results.py      # results/<machine>/hadamard_summary.csv and hadamard_benchmark.html/.png
```

- `bench_O*` (the sequential reference) run pinned on `REF_CPU`: unpinned, the scheduler may put them
  on an E-core, 30 to 50% slower.
- The other executables use every core of the machine, with each framework's default thread count
  (OpenMP and TBB: one thread per hardware thread, hyper-threads included).
- `run_benchmarks.sh` also times NumPy (`np.multiply(a, b, out=c)`, [`bench_numpy.py`](bench_numpy.py))
  pinned on `REF_CPU` as another reference, when the build directory contains the `bench_O*`
  executables. It uses `$PYTHON` (default `python3`), which needs NumPy.
- Google Benchmark records the host name in the JSON files: `run_benchmarks.sh` and
  `run_core_budget.sh` remove it, so that the results can be published. After running an executable
  by hand (StarPU CPU + GPU, SYCL device), remove it with `sed -i '/^ *"host_name": /d' results/*/*.json`.
- `plot_results.py` names each series after its JSON file and takes the median of the repetitions.
  The figure has one row per family (compiler on 1 core, CPU parallel, offload runtimes), with the
  `-O3 -march=native` reference dashed in each row. Dotted vertical lines mark the size where the
  3 arrays fill the L1, L2 and L3 caches of one core (cache sizes recorded by Google Benchmark): the
  parallel versions spread the arrays over the L1 and L2 caches of all their cores, so their limits
  are further right.

### Comparing machines

Run the procedures on each machine (each gets its own folder, named after its CPU or `MACHINE`), gather the `results/<machine>/`
folders in one repository, then run `python plot_results.py`. Besides the figure of each machine, it
writes `results/hadamard_comparison.html/.png`: every series measured on two machines or more, one
color per series and one line style per machine. Only the executables built on both machines are
compared (e.g. no CUDA on a laptop without an NVIDIA GPU).

### Sub-procedure: same cores for every CPU backend

In the main procedure, OpenMP and TBB use 24 threads while StarPU uses 15 workers: they do not have
the same resources. `run_core_budget.sh` runs OpenMP, TBB and StarPU on the same core sets, given as
`label=cpulist` (find the numbering of your CPU with `lscpu --extended`):

```bash
# i7-13700F: CPUs 0-15 are the 8 P-cores (2 hyper-threads each), CPUs 16-23 the 8 E-cores
./run_core_budget.sh "build build-starpu" \
    p1=0 p8=0,2,4,6,8,10,12,14 p8e8=0,2,4,6,8,10,12,14,16-23 \
    -- --benchmark_repetitions=5
```

Results go to `results/<machine>/bench_<backend>_<label>.json`. OpenMP and TBB start one thread per CPU of
the set; StarPU gets one worker per CPU minus one, the remaining CPU being for the main thread.

### Sub-procedure: SYCL device

A SYCL queue runs on one device, chosen at run time. The name of the device used is recorded in the
JSON output (`"sycl_device"` in `context`). Choose it with `ONEAPI_DEVICE_SELECTOR`
(`sycl-ls` lists the available devices), one output file per device:

```bash
exe=build-sycl/bench_sycl
opts="--benchmark_repetitions=5 --benchmark_out_format=json"
out=results/$(./machine_name.sh)
ONEAPI_DEVICE_SELECTOR=opencl:cpu $exe $opts --benchmark_out=$out/bench_sycl_cpu.json
ONEAPI_DEVICE_SELECTOR=level_zero:gpu $exe $opts --benchmark_out=$out/bench_sycl_gpu.json  # Intel GPU (e.g. integrated)
ONEAPI_DEVICE_SELECTOR=cuda:gpu   $exe $opts --benchmark_out=$out/bench_sycl_gpu.json  # NVIDIA GPU, needs the Codeplay plugin
```

There is no "SYCL on CPU + GPU" mode: a queue is bound to one device, splitting the work between two
queues would have to be written by hand. Running one computation on CPU and GPU together is what
StarPU does (`bench_starpu_cuda`, see above).

## Results

Machine: Intel Core i7-13700F (8 P-cores + 8 E-cores, 24 threads; L2 2 MB per P-core, L3 30 MB),
32 GB RAM, NVIDIA GeForce RTX 4070 Ti (PCIe). GCC 16.2, CUDA 13.5, oneAPI `icpx` 2026.0, oneTBB 2023.2,
StarPU 1.4.12, NumPy 2.4. December 2026.

These results were measured with the previous procedure (December 14): sizes with a factor 4,
a sequential reference inside every executable, GPU versions with transfers only, SYCL device not
recorded. Rerun with the [main procedure](#main-procedure) and the sub-procedures to update them.

Files: [`results/Intel_Core_i7-13700F/`](results/Intel_Core_i7-13700F/). How it was run (5 repetitions, median; at the time,
outputs went directly to `results/` and NumPy was timed by `plot_results.py`):

```bash
# sequential-only executables (O0, O2, O3, O3_native), pinned on a P-core
taskset -c 0 build/bench_O3 --benchmark_repetitions=5 --benchmark_out=results/bench_O3.json --benchmark_out_format=json
# parallel backends (openmp, tbb, cuda, sycl, starpu): all cores
STARPU_NCPU=15 ./run_benchmarks.sh build-starpu --benchmark_repetitions=5
```

The sequential executables are pinned on a P-core: unpinned, the scheduler can put the process on
an E-core (30 to 50% slower), which gave a fake 5x difference between `-O2` and `-O3` in a first run.

![](results/Intel_Core_i7-13700F/hadamard_benchmark.png)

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
  sequential version was 3x slower (`bench_starpu/sequential` in the CSV). This is why the parallel
  executables no longer measure the sequential version.
- CUDA is slower than one CPU core at every size: each call allocates GPU memory and copies 3 arrays over
  PCIe, which gives ~14 GB/s, below one CPU core. A GPU only pays off when the data stays on the GPU
  between calls, or when the computation per byte is much larger than one multiplication.
- SYCL runs on the CPU here (the i7-13700F has no integrated GPU, and no SYCL plugin for NVIDIA GPUs is
  installed): `malloc_device` + copies + kernel launch cost ~77 us per call and it stays below the
  sequential version. To run it on the RTX 4070 Ti, install Codeplay's "oneAPI for NVIDIA GPUs" plugin.
- Unexplained at 2^20 (24 MB for the 3 arrays, close to the 30 MB of L3): the `-O2` / `-O3` loop reaches
  only 14 GB/s, less than in main memory (34 GB/s at 2^22), while `-march=native` reaches 25 GB/s and
  NumPy 56 GB/s (hence NumPy "2.4x faster than C" at this size only). On a laptop with a smaller L3,
  neither the alignment of the arrays nor huge pages changed the speed. A guess is that the arrays
  barely fit in the L3 and evict each other; the factor 2 between sizes should show where it starts.

### Second machine: Intel Core Ultra 5 325 (laptop)

Machine: Intel Core Ultra 5 325 (4 P-cores + 4 low-power E-cores, 8 threads; L2 3 MB per P-core,
L3 12 MB shared by the P-cores), 32 GB RAM, no NVIDIA GPU. GCC 15.2, oneTBB 2022.3, StarPU 1.4.10,
oneAPI `icpx` 2026.2, NumPy 2.4. December 15, 2026, with the [main procedure](#main-procedure) (no
CUDA on this machine) and the [SYCL device](#sub-procedure-sycl-device) sub-procedure: SYCL on the CPU
(OpenCL) and on the integrated Intel GPU (Level Zero, which shares the main memory with the CPU).

Files: [`results/Intel_Core_Ultra_5_325/`](results/Intel_Core_Ultra_5_325/). How it was run:

```bash
REF_CPU=0 STARPU_NCPU=7 ./run_benchmarks.sh build --benchmark_repetitions=5
source /opt/intel/oneapi/setvars.sh
./run_benchmarks.sh build-sycl bench_sycl --benchmark_repetitions=5    # default device: the CPU, before
                                                                      # the GPU runtime was installed;
                                                                      # then renamed bench_sycl_cpu.json
ONEAPI_DEVICE_SELECTOR=level_zero:gpu build-sycl/bench_sycl --benchmark_repetitions=5 \
    --benchmark_out_format=json --benchmark_out=results/$(./machine_name.sh)/bench_sycl_gpu.json
```

![](results/Intel_Core_Ultra_5_325/hadamard_benchmark.png)

Time per product (microseconds); bandwidth = 24 bytes per element / time:

| n (size of one array) | 2^10 (8 KB) | 2^14 (128 KB) | 2^18 (2 MB) | 2^20 (8 MB) | 2^22 (32 MB) | 2^26 (512 MB) | Bandwidth at 2^26 |
|---|---|---|---|---|---|---|---|
| sequential `-O0` | 1.89 | 18.1 | 330 | 1390 | 5360 | 122000 | 13 GB/s |
| sequential `-O2` | 0.14 | 4.66 | 153 | 657 | 2860 | 53500 | 30 GB/s |
| sequential `-O3` | 0.14 | 3.90 | 154 | 662 | 2870 | 53500 | 30 GB/s |
| sequential `-O3 -march=native` | 0.13 | 4.29 | 155 | 755 | 3540 | 61900 | 26 GB/s |
| OpenMP | 20.5 | 20.9 | 52.7 | 502 | 1720 | 25800 | 62 GB/s |
| TBB | 8.2 | 12.0 | 42.5 | 261 | 1320 | 22500 | 71 GB/s |
| StarPU (7 workers) | 250 | 157 | 183 | 486 | 1700 | 26000 | 62 GB/s |
| SYCL on the CPU, with transfers | 168 | 237 | 1540 | 4700 | 17100 | 183000 | 9 GB/s |
| SYCL on the CPU, resident | 48.8 | 53.0 | 66.2 | 221 | 1270 | 22600 | 71 GB/s |
| SYCL on the integrated GPU, with transfers | 69.6 | 133 | 678 | 2690 | 10300 | 548000 | 3 GB/s |
| SYCL on the integrated GPU, resident | 12.6 | 18.4 | 99 | 308 | 1180 | 19100 | 84 GB/s |
| NumPy `np.multiply(out=c)` | 0.28 | 3.06 | 145 | 706 | 3380 | 64900 | 25 GB/s |

All results were checked against `std::transform`: no implementation gave a wrong result.

What differs from the i7-13700F:

- One core in main memory gives about the same bandwidth (30 GB/s against 34 GB/s): one core cannot
  saturate the memory on either machine.
- All cores in main memory give about the same bandwidth too (62 to 71 GB/s against 69 to 73 GB/s),
  with 8 threads instead of 24: at that size the memory is the limit, not the number of cores.
- In the caches the i7 goes twice as high (best: 289 GB/s with TBB against 148 GB/s here): more cores,
  hence more L1 and L2 in total.
- The parallel overheads are larger here (TBB ~8 us, OpenMP ~20 us, StarPU 150 to 250 us), so the
  parallel versions beat the sequential one from about the same sizes: TBB from 2^16, OpenMP from
  2^17, StarPU from 2^19.
- `-march=native` is slower than plain `-O3` in main memory here (26 against 30 GB/s), which the i7
  does not show. Not investigated.
- SYCL on the CPU: the resident version behaves like another CPU parallel backend, with a larger
  overhead (~50 us per call against ~8 us for TBB): it beats the sequential version from 2^18 and
  reaches the same bandwidths as TBB (119 GB/s in the caches, 71 GB/s in main memory). The version
  with transfers allocates "device" memory and copies the arrays at each call, even though the device
  is the CPU itself: 9 GB/s at best, slower than one core at every size.
- SYCL on the integrated GPU: resident, it is the fastest version in main memory (84 GB/s against
  71 GB/s for TBB, from 2^22), with a small overhead (~13 us per call); it beats the sequential version
  from 2^18. The GPU reads the same memory as the CPU; probably its many threads keep more memory requests
  in flight. With transfers, the copies stay in the same memory yet cost more than the kernel: 11 GB/s
  at best (2^25), and only 3 GB/s at 2^26 (0.49 to 0.64 s per call against 73 ms at 2^25, while the
  resident version stays normal at this size). Not explained: the allocation and copies of
  3 x 512 MB at each call.
- No dip at the L3 limit: with a factor 2 between sizes, the `-O2` / `-O3` bandwidth goes down
  smoothly from 40 GB/s (2^19, the 3 arrays fill the 12 MB of L3) to 30 GB/s (main memory). The dip
  of the i7 at 2^20 is to be checked with its rerun.

### Comparison of the two machines

`plot_results.py` draws the series measured on both machines (solid: laptop, dashed: i7). The i7
series still come from the previous procedure (sizes with a factor 4, StarPU with 15 workers).

![](results/hadamard_comparison.png)

## Formatting

C++ / CUDA files follow the `.clang-format` file at the root of the repository. They are formatted
automatically at each commit by pre-commit (`pre-commit install` once), or by hand with
`clang-format -i <file>`. VS Code's C/C++ extension also uses this file ("Format Document").

## Notes

- The Hadamard product does 1 multiplication per 24 bytes moved: it is limited by memory bandwidth,
  not by computation. Expect speed-ups from SIMD / threads mostly while the arrays fit in cache;
  the bandwidth plot shows it.
- Bandwidth is counted as 24 bytes per element (`a` and `b` read, `c` written). On a CPU, writing `c`
  first reads its cache line ("write-allocate"), so about 32 bytes per element actually move: the
  real bandwidth is ~1.33x the reported one. The convention is the same for every version.
- GPU versions with transfers include allocations and host <-> device copies; the resident versions
  only time the kernel (see the top of this file).
- Timings are wall-clock (`UseRealTime`), so multi-threaded and GPU versions are measured correctly.
- For stable results: close other programs, plug in the laptop, and use `--benchmark_repetitions`.
  Google Benchmark warns about CPU frequency scaling and ASLR, which add noise.
- StarPU: `starpu_init` can hang because hwloc's `gl` plugin waits on the X11 display.
  `run_benchmarks.sh` sets `HWLOC_COMPONENTS=-gl`; set it yourself when running `bench_starpu` directly.
- StarPU workers busy-wait on their core, and the thread that submits the tasks needs one too:
  use one worker less than the number of cores, e.g. `STARPU_NCPU=7` on 8 cores.
