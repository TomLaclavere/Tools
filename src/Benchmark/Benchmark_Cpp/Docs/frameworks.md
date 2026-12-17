# Parallel frameworks compared on the Hadamard product

This document explains the frameworks used in this benchmark: what each one is, how it organises
the work, how it is used in [`src/`](../src/), what went wrong while writing it, and what the
measurements say. It ends with a side-by-side comparison and a guide for choosing one.

The numbers come from [`results/Intel_Core_i7-13700F/hadamard_summary.csv`](../results/Intel_Core_i7-13700F/hadamard_summary.csv), measured
on an Intel Core i7-13700F (8 P-cores + 8 E-cores, 24 threads, L2 2 MB per P-core, L3 30 MB,
about 70 GB/s of RAM bandwidth) with an NVIDIA RTX 4070 Ti. A few experiments that are not in the
CSV (thread counts, TBB partitioners, StarPU worker counts) were run on a laptop with an Intel
Core Ultra 5 325 (4 P-cores + 4 E-cores): they are marked "laptop".

These results were measured on December 17, 2026 with the current procedure (see the README): sizes
with a factor 2, GPU versions with transfers and resident, core-budget runs, StarPU on CPU + GPU.

Contents:

1. [The test problem](#1-the-test-problem)
2. [Vocabulary](#2-vocabulary)
3. [The compiler: optimisation levels](#3-the-compiler-optimisation-levels)
4. [OpenMP](#4-openmp)
5. [oneTBB](#5-onetbb)
6. [StarPU](#6-starpu)
7. [SYCL](#7-sycl)
8. [CUDA](#8-cuda)
9. [NumPy (reference)](#9-numpy-reference)
10. [Side-by-side comparison](#10-side-by-side-comparison)
11. [Which one to choose](#11-which-one-to-choose)
12. [Limits of this benchmark](#12-limits-of-this-benchmark)

---

## 1. The test problem

```cpp
c[i] = a[i] * b[i]    // i = 0 .. n-1, double precision
```

For each element the processor reads 16 bytes (`a[i]`, `b[i]`), writes 8 bytes (`c[i]`) and does
**one** multiplication. That is 1 operation per 24 bytes moved: the processor waits for memory far
more than it computes. The problem is **memory-bound**, and the speed is measured as a bandwidth
(bytes moved per second) rather than in operations per second.

The interesting consequence: the speed depends mostly on **where the data is**. Sizes go from
2^10 to 2^26 elements per array, so the three arrays together go from 24 KB (fits in the L1 cache
of one core) to 1.5 GB (main memory only).

| n | 3 arrays | Where they fit on the i7-13700F |
|---|---|---|
| 2^10 | 24 KB | L1 of one core (48 KB) |
| 2^14 | 384 KB | L2 of one core (2 MB) |
| 2^18 | 6 MB | L2 of all cores together, or L3 |
| 2^20 | 24 MB | L3 (30 MB) |
| 2^22 and more | 96 MB to 1.5 GB | main memory only |

Each framework is therefore judged on two things:

- **Overhead**: the fixed cost of one call, seen at small n (how long to start the work).
- **Bandwidth**: the speed at large n (can it saturate the memory?).

## 2. Vocabulary

**SIMD / vectorisation.** One instruction processes several values at once: SSE2 registers hold
2 doubles (16 bytes), AVX2 registers 4 doubles (32 bytes). The compiler turns a loop into SIMD
instructions when it can prove it is safe.

**Thread.** An independent flow of instructions sharing the memory of the process. Several threads
run on several cores at the same time.

**Fork-join.** A model where a main thread starts a team of threads for a parallel section, then
waits for all of them at the end of it (the "join").

**Task.** A piece of work handed to a runtime, which decides when and on which core it runs.

**Work stealing.** Each thread has its own queue of tasks; a thread with nothing to do takes
("steals") work from another one's queue. It balances the load without a central scheduler.

**Host / device.** For GPUs: the host is the CPU and its RAM, the device is the GPU and its own
memory. Data must be copied between them over the PCIe bus.

**Aliasing.** Two pointers designating overlapping memory. If `c` may overlap `a`, writing `c[0]`
may change `a[1]`, and the compiler cannot read `a[0..3]` before writing `c[0..3]`: it cannot
vectorise. See [section 3](#3-the-compiler-optimisation-levels).

**Hybrid CPU.** Intel processors since the 12th generation mix fast P-cores and slower E-cores.
Splitting the work in equal parts makes the P-cores wait for the E-cores.

---

## 3. The compiler: optimisation levels

**What it is.** Not a framework, but the base of everything else: the same sequential loop
([`hadamard_sequential.cpp`](../src/hadamard_sequential.cpp)) compiled with different GCC flags.

| Flag | What GCC does |
|---|---|
| `-O0` | No optimisation: every variable goes through memory, one element per iteration. Used for debugging. |
| `-O2` | Standard optimisations; since GCC 12 it also vectorises simple loops (SSE2, 2 doubles at once). |
| `-O3` | More aggressive: more vectorisation, loop versioning, unrolling. |
| `-march=native` | Use every instruction set of the build machine (AVX2: 4 doubles at once). The binary may not run on an older CPU. |

**The aliasing problem.** Without more information, GCC must assume `a`, `b` and `c` may overlap.

- At `-O2` it then does not vectorise.
- At `-O3` it vectorises but "versions" the loop: it generates a vector and a scalar version and
  tests at run time whether the arrays overlap (message `loop versioned for vectorization because
  of possible aliasing` with `-fopt-info-vec`).

Two ways to promise there is no overlap:

| | `__restrict__` | `#pragma GCC ivdep` |
|---|---|---|
| Applies to | one pointer | the next loop |
| Promise | "no other pointer reaches this memory" | "iterations do not depend on each other" |
| Works well on | function parameters | any loop |
| Portability | GCC, Clang, MSVC (`__restrict`) | GCC (Clang: `#pragma clang loop vectorize(assume_safety)`) |

Both are promises the compiler does not check: if they are false, the result is wrong without any
warning. The sequential version uses `__restrict__` on its parameters, which is why `-O2` and `-O3`
give the same speed here.

Check what the compiler did with:

```bash
g++ -O3 -march=native -Iinclude -fopt-info-vec -c src/hadamard_sequential.cpp -o /dev/null
```

**Results** (one thread, pinned on a P-core):

| n | `-O0` | `-O2` | `-O3` | `-O3 -march=native` |
|---|---|---|---|---|
| 2^10 (L1) | 0.87 us | 0.11 us | 0.11 us | 0.10 us (257 GB/s; 381 GB/s at 2^11) |
| 2^20 (L3) | 1880 us | 1790 us | 1740 us | 997 us |
| 2^26 (RAM) | 69 ms (23 GB/s) | 48 ms (34 GB/s) | 48 ms | 50 ms |

- In cache, the flags matter a lot: `-O2` is up to 8.6x faster than `-O0`; AVX2 adds 1.1x to 1.6x
  in L1 only.
- From 2^19 to 2^21 the `-O2` / `-O3` loop is anomalously slow (13 to 20 GB/s, below its main-memory
  speed), `-march=native` less so (22 to 32 GB/s); not explained (see the README).
- In main memory, they barely matter: one core cannot pull more than ~34 GB/s, however fast it
  computes. To go further, several cores must read memory at the same time: the next sections.

---

## 4. OpenMP

**What it is.** A standard (since 1997) of compiler directives (`#pragma omp ...`) for shared-memory
parallelism in C, C++ and Fortran. The compiler and its runtime (libgomp for GCC) do the work; it
is enabled with `-fopenmp`. Without that flag the pragmas are ignored and the code stays sequential.

**Programming model: fork-join on loops.** The main thread meets a parallel region, wakes a team of
threads (kept in a pool between regions), splits the loop iterations among them, and waits for all
of them at the end.

**In this project** ([`hadamard_openmp.cpp`](../src/hadamard_openmp.cpp)):

```cpp
#pragma omp parallel for simd
for (std::size_t idx = 0; idx < n; idx++)
    c[idx] = a[idx] * b[idx];
```

- `parallel` creates the team, `for` splits the iterations, `simd` asks to vectorise each thread's
  part.
- With GCC the default schedule is `static`: the iterations are cut into one contiguous block per
  thread, decided once. Other choices: `schedule(dynamic, chunk)` (threads take chunks as they
  finish), `schedule(guided)` (decreasing chunks).
- The number of threads comes from `OMP_NUM_THREADS` (default: all hardware threads).

**Pitfalls met.**

- `__restrict__` alone was not enough: OpenMP moves the loop body into a separate function
  ("outlining") and the promise is lost on the way. `simd` restores vectorisation, because it
  asserts the iterations can run in SIMD lanes.
- The main thread is part of the team: 8 threads on 8 cores means 8 workers, not 9.

**Results.**

| n | sequential | OpenMP |
|---|---|---|
| n | sequential | OpenMP, 24 threads | OpenMP, 8 P-cores |
|---|---|---|---|
| 2^10 | 0.10 us | 16.2 us | 4.4 us |
| 2^18 | 90 us | 37.0 us (170 GB/s) | 12.9 us (487 GB/s) |
| 2^26 | 50 ms | 24.5 ms (66 GB/s) | 22.0 ms (73 GB/s) |

- Overhead: waking and joining 24 threads costs ~16 us per call, 8 threads ~4.4 us. Below ~2^17
  elements (2^16 on the 8 P-cores), the sequential loop is faster.
- At 2^18, each thread's share fits in its own L2: the aggregated cache bandwidth reaches 487 GB/s on
  the 8 P-cores (laptop: speed-up of 7.5x with 4 threads, more than the thread count, for the same
  reason).
- In main memory, about 2x the sequential version: the RAM is saturated, more threads do not help
  (laptop: 4 threads already reach the ~60 GB/s limit).
- On a hybrid CPU, `static` makes every thread wait for the slowest one: adding the 8 E-cores to the
  8 P-cores halves the cache bandwidth (221 GB/s at 2^18) and lowers the RAM bandwidth (63 GB/s),
  and the 24 threads of the default setting are worse still (`run_core_budget.sh`, see the README).

**Strengths**: one line on an existing loop, standard, supported by every major compiler, no extra
dependency with GCC. **Weaknesses**: built for loops; irregular or nested work is harder;
static splitting suffers on hybrid CPUs.

---

## 5. oneTBB

**What it is.** Intel's Threading Building Blocks, now oneTBB (open source, part of oneAPI): a C++
template **library**, no compiler support needed. It provides parallel algorithms
(`parallel_for`, `parallel_reduce`, `parallel_sort`...), concurrent containers and a task scheduler.

**Programming model: tasks and work stealing.** `parallel_for` recursively splits a range into
sub-ranges and creates tasks from them. Each worker thread processes its own tasks; an idle thread
steals one from a busy thread. The main thread takes part in the work.

**In this project** ([`hadamard_tbb.cpp`](../src/hadamard_tbb.cpp)):

```cpp
tbb::parallel_for(tbb::blocked_range<std::size_t>(0, n),
                  [&](const tbb::blocked_range<std::size_t>& r)
                  {
#pragma GCC ivdep
                      for (std::size_t idx = r.begin(); idx != r.end(); ++idx)
                          c[idx] = a[idx] * b[idx];
                  });
```

- `blocked_range(0, n)` is the iteration space; TBB cuts it into pieces.
- The lambda receives one piece `r` and processes it with an ordinary loop.
- The **partitioner** (optional last argument) decides how finely to cut:

| Partitioner | Behaviour |
|---|---|
| `auto_partitioner` (default) | Starts with a few large pieces, splits more when threads steal. Adapts to the load. |
| `static_partitioner` | One piece per thread, no stealing: like OpenMP `static`. Lowest overhead. |
| `affinity_partitioner` | Remembers which thread processed which piece and replays it at the next call, so each piece finds its data in the same core's cache. Must outlive the call (e.g. `static` variable). |

**Pitfalls met.**

- The pointers are captured by the lambda and `__restrict__` is lost: `#pragma GCC ivdep` restores
  vectorisation.
- An `affinity_partitioner` declared as a local variable is recreated at each call and behaves like
  `auto`: no error, just no effect.

**Partitioner experiment** (laptop, 4P + 4E cores):

| n | auto | static | affinity (local) | affinity (`static` variable) |
|---|---|---|---|---|
| 2^10 | 5.9 us | 2.2 us | 6.2 us | 5.4 us |
| 2^18 | 28.9 us | 18.8 us | 27.9 us | 19.3 us |
| 2^20 | 154 us | 285 us | 140 us | 125 us |
| 2^26 | 23.3 ms | 24.2 ms | 23.2 ms | 22.0 ms |

- `static`: cheapest start, and the same piece goes to the same core at each call (cache reuse at
  2^18), but at 2^20 the P-cores wait for the E-cores: 2x slower than `auto`.
- `affinity` kept alive: work stealing **and** cache reuse, best at 2^20. Its gain at 2^18 comes
  from calling the function repeatedly on the same arrays, which is what a benchmark does; a single
  call would not benefit. The committed version keeps the default `auto`.

**Results** (i7-13700F, `auto`, 24 threads).

| n | sequential | TBB |
|---|---|---|
| 2^10 | 0.10 us | 7.0 us |
| 2^18 | 90 us | 27.0 us (233 GB/s) |
| 2^26 | 50 ms | 23.1 ms (70 GB/s) |

- Overhead ~7 us, less than half of OpenMP's with 24 threads: TBB beats sequential from 2^17 elements.
- Same RAM limit as OpenMP at large n.
- Insensitive to the core set: 229 to 242 GB/s in cache and 70 to 77 GB/s in RAM on the 8 P-cores,
  the 16 cores or the 24 threads, where OpenMP ranges from 170 to 487 GB/s. Work stealing absorbs the
  P-core / E-core difference.

**Strengths**: pure C++ library (any compiler), adapts to uneven loads and hybrid CPUs, composes well
(nested `parallel_for` do not oversubscribe the machine), rich set of algorithms. **Weaknesses**: an
extra dependency, more verbose than a pragma, lambdas hide pointer information from the compiler.

---

## 6. StarPU

**What it is.** A task-based runtime system developed at Inria (C library, LGPL). It is designed for
heterogeneous machines (CPUs + GPUs, possibly several nodes with MPI): the programmer describes tasks
and the data they access, StarPU schedules the tasks on the available processing units and moves the
data where needed.

**Programming model: tasks + data handles.** Four ideas:

| Concept | Role | In the code |
|---|---|---|
| Codelet | An operation, with one implementation per kind of unit (CPU, CUDA, OpenCL...) and the access mode of each data | `starpu_codelet hadamard_cl` |
| Data handle | A piece of data registered with StarPU; StarPU then manages its copies and coherence | `starpu_vector_data_register` |
| Task | A codelet applied to handles; submitted asynchronously | `starpu_task_insert` |
| Workers | One thread per CPU core (and per GPU), started by `starpu_init` | `hadamard_starpu_init()` |

The access modes (`STARPU_R`, `STARPU_W`, `STARPU_RW`) do two jobs: StarPU deduces the dependencies
between tasks from them (a task reading `c` waits for the one writing `c`), and decides which copies
are needed (`W` means the old content of `c` does not need to be transferred to a GPU).

**In this project** ([`hadamard_starpu.cpp`](../src/hadamard_starpu.cpp)), one call does:

```
register a, b, c          -> 3 handles
partition a, b, c         -> each cut into nb_workers chunks, with the same filter
task_insert x nb_workers  -> one task per chunk, asynchronous
unpartition a, b, c       -> waits for the tasks, gathers the chunks in main memory
unregister a, b, c        -> gives the arrays back
```

- `starpu_init` / `starpu_shutdown` are expensive (topology discovery, thread creation): they are
  called once, in `hadamard_starpu_init()` / `hadamard_starpu_shutdown()`, outside the timing.
- The partition uses `starpu_vector_filter_block` with one chunk per worker
  (`starpu_worker_get_count()`). Without partitioning, a single task runs on a single core.
- The CPU kernel receives `void* buffers[]` and reads each chunk with `STARPU_VECTOR_GET_PTR` /
  `STARPU_VECTOR_GET_NX`; it does not know it works on a part of the array.

**Pitfalls met.**

- The mode list of `starpu_task_insert` is a list of (mode, handle) pairs ending with `0`; the modes
  must match those of the codelet, otherwise StarPU aborts with an assertion.
- On Ubuntu, `starpu_init` hangs because hwloc's `gl` plugin waits on the X11 display:
  `HWLOC_COMPONENTS=-gl` (set by `run_benchmarks.sh`).
- The workers busy-wait (they spin on their core waiting for tasks), and the main thread, which
  submits the tasks, needs a core too. With as many workers as cores, the two fight for a core:

| Workers (laptop, 8 cores, 1 task) | 1 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| Time at n = 2^10 | 9.8 us | 16 us | 29 us | 69 us | ~500 us |

  Use one worker less than the number of cores (`STARPU_NCPU=15` on the i7, 7 on the laptop).
- A StarPU built with CUDA starts a CUDA worker by default, which also takes a core:
  `STARPU_NCUDA=0` for CPU-only runs.
- Because the workers spin during the whole run, a sequential loop measured in the same process is
  3x slower. This is why the parallel executables no longer measure the sequential version: the
  reference comes from the `bench_O*` executables only.

**Results** (15 workers).

| n | sequential | StarPU |
|---|---|---|
| 2^10 | 0.10 us | 118 us |
| 2^18 | 90 us | 131 us |
| 2^20 | 997 us | 243 us |
| 2^26 | 50 ms | 22.5 ms (72 GB/s) |

- Overhead ~120 us per call: 3 registrations, 3 partitions, 15 tasks, the scheduler, 3
  unpartitions, 3 unregistrations. StarPU only beats the sequential loop from 2^19 elements.
  (~90 us on December 14, with StarPU built without CUDA; not investigated.)
- At large n it saturates memory like OpenMP and TBB.

**CPU + GPU** (`bench_starpu_cuda`, `dmda` scheduler, data on the host):

| n | CPU workers only (15) | GPU worker only | both (14 CPU + 1 GPU) |
|---|---|---|---|
| 2^10 | 180 us | 31 us | 183 us |
| 2^20 | 290 us | 1370 us | 293 us |
| 2^26 | 23.2 ms (69 GB/s) | 99 ms (16 GB/s) | 43.8 ms (37 GB/s) |

- The GPU worker alone is limited by PCIe: StarPU copies each chunk to the GPU and `c` back at
  each call, as the CUDA version with transfers does (16 against 13 GB/s).
- Both together are 2x slower than the CPU workers alone at 2^26: the scheduler gives chunks to the
  GPU, whose transfers cost more than the computation they save. CPU + GPU pays off when tasks carry
  more computation per byte, or when data stays on the GPU across tasks.

**Strengths**: one program for CPUs and GPUs together, automatic data transfers and dependencies,
choice of schedulers (`STARPU_SCHED`), performance models, traces for analysis. Its value appears
with many tasks of different kinds and durations, on mixed hardware. **Weaknesses**: the highest
overhead per call, a verbose C API, harder installation, and a bad fit for one small operation
like this one.

---

## 7. SYCL

**What it is.** A Khronos standard (like OpenCL and Vulkan) for single-source heterogeneous
programming in standard C++17: the same file contains host code and device kernels (lambdas). The
main implementation is Intel's DPC++ (`icpx`, oneAPI); AdaptiveCpp is another one. The same code
can target CPUs (through OpenCL), Intel GPUs (Level Zero), and NVIDIA or AMD GPUs with plugins.

**Programming model: queues and kernels.** A `sycl::queue` is bound to one device. Work is submitted
to the queue (memory copies, kernels) and runs asynchronously; `wait()` blocks until it is done.
Memory can be managed in two ways:

- **USM** (Unified Shared Memory, used here): plain pointers, `malloc_device` / `memcpy` / `free`,
  close to CUDA.
- **Buffers and accessors**: the runtime tracks which kernel reads or writes which buffer, and copies
  and orders automatically (closer to StarPU's handles).

**In this project** ([`hadamard_sycl.cpp`](../src/hadamard_sycl.cpp), condensed):

```cpp
static sycl::queue q{sycl::default_selector_v};   // created once: device selection is slow

double* d_a = sycl::malloc_device<double>(n, q);   // same for d_b, d_c
q.memcpy(d_a, a, n * sizeof(double));             // same for d_b
q.wait();
q.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> idx) { d_c[idx] = d_a[idx] * d_b[idx]; }).wait();
q.memcpy(c, d_c, n * sizeof(double)).wait();
sycl::free(d_a, q);                               // same for d_b, d_c
```

- `parallel_for` over a `range<1>{n}` launches one work-item per element; the runtime groups them.
- `default_selector_v` picks the "best" device available. Set `ONEAPI_DEVICE_SELECTOR`
  (e.g. `opencl:cpu`, `level_zero:gpu`) to force one.

**Pitfalls met.**

- On the i7-13700F there is no integrated GPU, and Codeplay's NVIDIA plugin is no longer distributed
  as a binary for recent oneAPI versions (since 2025.3 the CUDA adapter comes as source code with the
  open-source compiler): SYCL ran on the CPU through OpenCL. In the version with transfers, the
  allocations and copies, useless on a CPU, are still done.
- Many Intel integrated GPUs have no native double precision: a `double` kernel may fail there.

**Results** (on the CPU).

| n | sequential | SYCL, with transfers | SYCL, resident |
|---|---|---|---|
| 2^10 | 0.10 us | 87 us | 18 us |
| 2^18 | 90 us | 1650 us | 45 us (140 GB/s) |
| 2^26 | 50 ms | 100 ms (16 GB/s) | 24 ms (67 GB/s) |

- With transfers: overhead ~87 us per call (allocations, copies, kernel launch through OpenCL), and
  slower than one core at every size, because each call copies `a` and `b` and then `c` again.
- Resident: a CPU backend like the others, overhead ~18 us, faster than sequential from 2^17,
  67 GB/s in RAM.
- On a GPU, see the laptop results in the README (SYCL on an integrated Intel GPU).

**Strengths**: standard C++, one source for CPUs and GPUs of several vendors, no vendor lock-in.
**Weaknesses**: needs a dedicated compiler, performance depends on the backend and plugins, and a
code written for a GPU (explicit copies) is wasteful on a CPU.

---

## 8. CUDA

**What it is.** NVIDIA's platform for programming its GPUs: a C++ dialect compiled by `nvcc`
(`.cu` files) and a runtime API. The reference for GPU computing, NVIDIA GPUs only.

**Programming model: a grid of threads.** A kernel (`__global__` function) is launched on a grid
of blocks of threads: `kernel<<<blocks, threads>>>(...)`. Each thread computes its global index
from `blockIdx`, `blockDim` and `threadIdx` and processes one element. The GPU runs thousands of
threads at once and hides memory latency by switching between them. The GPU has its own memory:
data must be allocated there and copied over PCIe.

**In this project** ([`hadamard_cuda.cu`](../src/hadamard_cuda.cu)):

```cpp
__global__ void hadamard_kernel(const double* __restrict__ a, const double* __restrict__ b,
                                double* __restrict__ c, std::size_t n)
{
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) // the last block can go past n
        c[idx] = a[idx] * b[idx];
}
```

and on the host, at each call: `cudaMalloc` x3, `cudaMemcpy` host to device x2, launch with 256
threads per block, `cudaMemcpy` device to host (which also waits for the kernel), `cudaFree` x3.
Every call is checked by the `CUDA_CHECK` macro: CUDA errors are silent otherwise.

**Pitfalls met.**

- `nvcc` only accepts some GCC versions as host compiler: `-DCMAKE_CUDA_HOST_COMPILER=...`.
- The first CUDA call creates the GPU context (up to a few hundred ms) and lands in the first
  measurement.

**Results** (RTX 4070 Ti, transfers included).

| n | sequential (CPU) | CUDA, with transfers | CUDA, resident |
|---|---|---|---|
| 2^10 | 0.10 us | 67 us | 4.0 us |
| 2^20 | 997 us | 1890 us | 11.1 us (2.3 TB/s) |
| 2^26 | 50 ms | 121 ms (13 GB/s) | 3.9 ms (416 GB/s) |

- With transfers, slower than one CPU core at **every** size: each call moves 3 x n doubles over
  PCIe (~13 GB/s effective here) and allocates GPU memory.
- The kernel itself is not the problem. Resident, the multiplication on 2^26 elements takes 3.9 ms
  (416 GB/s, ~80% of the ~500 GB/s of the RTX 4070 Ti memory): the transfers and allocations take
  the remaining ~117 ms. Up to 2^20 the 3 arrays fit in the 48 MB of L2 of the GPU: 2.3 TB/s.
- Resident, the GPU is faster than the sequential version from 2^15 elements, with ~4 us per call.
- Lesson: a GPU pays off when data **stays on the GPU** across many operations, or when each byte
  carries a lot of computation (matrix products, stencils). Not for one multiplication per element
  on data that lives on the host.
- The `cuda_resident` variant measures exactly that case: `a` and `b` are copied once, outside the
  timing, and only the kernel is timed (`cudaDeviceSynchronize` after the launch, since the launch is
  asynchronous). `sycl_resident` does the same with SYCL.

**Strengths**: the most mature GPU ecosystem (cuBLAS, cuFFT, profilers), full control over the
hardware, best performance on NVIDIA GPUs. **Weaknesses**: NVIDIA only, explicit memory management,
host compiler constraints.

---

## 9. NumPy (reference)

`plot_results.py` times `np.multiply(a, b, out=c)` on the same sizes. NumPy's element-wise
operations ("ufuncs") are compiled C loops with SIMD dispatch for the running CPU, single-threaded.
`out=c` avoids allocating a new array at each call.

| n | best sequential C | NumPy |
|---|---|---|
| 2^10 | 0.10 us | 0.33 us |
| 2^20 | 997 us | 523 us |
| 2^26 | 48 ms | 50 ms (33 GB/s) |

- Small arrays: ~0.3 us of Python call overhead.
- Large arrays: as fast as C, since both are limited by memory.
- From 2^19 to 2^21 NumPy is 1.8x to 3.3x faster than the C loops, which are anomalously slow there
  (slower than in main memory). Huge pages and array alignment were tested on a laptop without
  effect; the cause is not known (see the README).
- See [`../../Benchmark_Python/Docs/frameworks.md`](../../Benchmark_Python/Docs/frameworks.md) for
  NumPy, Numba and JAX in detail.

---

## 10. Side-by-side comparison

**Design.**

| | OpenMP | oneTBB | StarPU | SYCL | CUDA |
|---|---|---|---|---|---|
| Kind | compiler directives | C++ library | runtime (C library) | C++ standard + compiler | language + runtime |
| Model | fork-join loops | tasks, work stealing | tasks + data handles | queues, kernels | grid of threads |
| Runs on | CPU (GPU offload possible) | CPU | CPU + GPU together | CPU, Intel / NVIDIA / AMD GPU | NVIDIA GPU |
| Load balancing | schedule clause | automatic (stealing) | scheduler policies | runtime | hardware |
| Data movement | none (shared memory) | none (shared memory) | automatic | explicit (USM) or automatic (buffers) | explicit |
| Main thread | works | works | submits and waits | submits and waits | submits and waits |
| Lines in `src/` | 9 | 15 | 88 (+30 for the CUDA codelet) | 88 (both variants) | 94 (both variants) |
| Installation | in GCC | one package | package or source build | oneAPI compiler | NVIDIA toolkit + GPU |

**Measurements** (i7-13700F / RTX 4070 Ti).

| | Time at 2^10 (overhead) | Faster than sequential from | Best bandwidth | Bandwidth at 2^26 |
|---|---|---|---|---|
| sequential `-O3 -march=native` | 0.10 us | - | 381 GB/s (L1, 2^11) | 32 GB/s |
| OpenMP, 24 threads | 16.2 us | 2^17 | 170 GB/s (2^18) | 66 GB/s |
| OpenMP, 8 P-cores | 4.4 us | 2^16 | 487 GB/s (2^18) | 73 GB/s |
| oneTBB | 7.0 us | 2^17 | 238 GB/s (2^20) | 70 GB/s |
| StarPU (15 workers) | 118 us | 2^19 | 105 GB/s (2^21) | 72 GB/s |
| StarPU, CPU + GPU | 183 us | 2^19 | 98 GB/s (2^21) | 37 GB/s |
| SYCL (CPU), with transfers | 87 us | never | 16 GB/s | 16 GB/s |
| SYCL (CPU), resident | 18 us | 2^17 | 219 GB/s (2^20) | 67 GB/s |
| CUDA, with transfers | 67 us | never | 13 GB/s | 13 GB/s |
| CUDA, resident | 4.0 us | 2^15 | 2259 GB/s (2^20, GPU L2) | 416 GB/s |
| NumPy | 0.33 us | - | 78 GB/s (2^15) | 33 GB/s |

What the table says:

1. **There is a size below which parallelism loses.** The overhead (4 to 180 us) must be small
   compared to the work. For 2^10 elements the work is 0.1 us: any framework is 40 to 1900 times
   slower than a plain loop.
2. **The best speed-ups are in the caches, not in RAM.** When each core's share fits in its L2,
   the cores add up their cache bandwidths (up to 487 GB/s). In RAM, all CPU frameworks hit the same
   ~70 GB/s wall, 2x one core.
3. **The CPU frameworks converge at large n.** OpenMP, TBB and StarPU are within 10% at 2^26: the
   choice between them is about overhead, ease of use and the kind of program, not peak speed.
4. **GPU code with host data is a transfer benchmark.** CUDA and SYCL with transfers, and StarPU's
   GPU worker, measure PCIe and allocations. With data resident on the GPU, its memory gives 6x the
   CPU's RAM bandwidth.

---

## 11. Which one to choose

| Situation | Good fit | Why |
|---|---|---|
| A loop over an array, CPU only, minimum effort | OpenMP | one pragma, no dependency |
| Uneven work, nested parallelism, hybrid CPU, library code | oneTBB | work stealing, composable, pure C++ |
| Many tasks of various kinds with dependencies, CPUs + GPUs together | StarPU | dependencies and data transfers handled by the runtime |
| GPU code that must run on several vendors, standard C++ | SYCL | portability |
| NVIDIA GPU, maximum performance, mature libraries | CUDA | ecosystem and control |
| Small arrays (here below ~2^16 elements) | sequential loop | parallel overhead dominates |
| Memory-bound work on data in RAM | a few threads of anything | more threads do not raise the RAM limit |

---

## 12. Limits of this benchmark

- **One operation, memory-bound.** A compute-bound kernel (matrix product, many operations per
  element) would show very different differences, especially for GPUs.
- **GPU timings with transfers** include allocations and copies at every call. The resident variants
  (`cuda_resident`, `sycl_resident`) time the kernel only.
- **SYCL did not run on the NVIDIA GPU** (no binary plugin): on the i7 its numbers are those of SYCL on
  a CPU; on the laptop it also ran on the integrated Intel GPU. The device is recorded in the JSON
  output, and `ONEAPI_DEVICE_SELECTOR` chooses it (see the README).
- **Different resources in the main procedure.** OpenMP and TBB use 24 threads, StarPU 15 workers.
  `run_core_budget.sh` runs them on the same core sets (results in the README).
- **Default settings.** No thread pinning (`OMP_PROC_BIND`), default schedules, default StarPU
  scheduler, one chunk per worker: each framework could be tuned further.
- **Two machines.** Overheads and cache effects depend on the core count, the cache sizes and the
  P-core / E-core mix; the laptop results (README) show the same trends with different values.
