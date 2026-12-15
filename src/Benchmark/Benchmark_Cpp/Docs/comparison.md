# Frameworks at a glance

A short comparison of the frameworks used in the Hadamard benchmark (`c[i] = a[i] * b[i]`), to read
the gaps between curves. Details and numbers: [frameworks.md](frameworks.md).

## What each one does

| Framework | What it does | Who runs the loop |
|---|---|---|
| Sequential (`-O0` to `-O3 -march=native`) | one core; the compiler vectorises (SIMD) from `-O2`/`-O3` | the calling thread |
| OpenMP | a pragma splits the loop into one static chunk per thread (fork-join) | a thread pool, main thread included |
| oneTBB | splits the range into tasks; idle threads steal work from busy ones | a thread pool, main thread included |
| StarPU | turns each chunk into a task on registered data; a scheduler picks a worker (CPU or GPU) and moves data if needed | dedicated workers; the main thread only submits and waits |
| SYCL | submits a kernel to a queue on a device (CPU or GPU) | the device runtime |
| CUDA | launches a kernel as a grid of GPU threads, one per element | the NVIDIA GPU |
| NumPy | calls a precompiled C loop | one core |

## The differences that explain the gaps

**1. Cost of starting the work (dominates small sizes).**
Sequential: none. OpenMP and TBB: wake a thread pool, a few microseconds. StarPU, SYCL, CUDA:
create tasks or kernels, go through a runtime, tens of microseconds. Below about 2^16 elements the
work itself takes less than this cost, so sequential wins.

**2. Where the data lives (dominates large sizes).**
CPU frameworks read the arrays in place (shared memory). The GPU must first receive them over PCIe
(about 25 GB/s), far slower than the GPU memory itself. "With transfers" variants measure PCIe;
"resident" variants measure the GPU.

**3. How many cores, and how they share memory.**
One core cannot saturate RAM; a few can. Once RAM bandwidth is reached (2^22 and above), more
threads change nothing: OpenMP, TBB and StarPU end at the same bandwidth. In cache (2^16 to 2^20),
each core has its own L1/L2, so more cores do help there.

**4. How the work is split.**
OpenMP: fixed equal chunks, cheapest. TBB: adaptive chunks with stealing, a bit more bookkeeping,
better on uneven cores (P and E cores). StarPU: one task per worker plus a scheduler decision per
task.

**5. Whether the inner loop is vectorised.**
All CPU kernels must compile to SIMD; aliasing between `a`, `b` and `c` can block it
(`__restrict__`, `#pragma GCC ivdep`). The `-O0` curve shows what is lost without it.

## Summary

| | Start cost | Uses many cores | Runs on GPU | Data copied | Best range |
|---|---|---|---|---|---|
| Sequential | none | no | no | no | small arrays |
| OpenMP | low | yes | no (here) | no | cache-sized and up |
| oneTBB | low | yes | no | no | cache-sized and up |
| StarPU | high | yes | yes, also both at once | automatic | large arrays, mixed hardware |
| SYCL | high | yes (CPU device) | yes | explicit (USM) | large arrays, portable code |
| CUDA | high | - | yes (NVIDIA) | explicit | large arrays already on the GPU |
| NumPy | very low | no | no | no | reference |
