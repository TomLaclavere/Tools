# Frameworks at a glance

A short comparison of the ways of computing used in the Python benchmarks, to read the gaps
between results. Details and numbers: [frameworks.md](frameworks.md).

## What each one does

| Framework | What it does | Who runs the computation |
|---|---|---|
| Pure Python | the interpreter runs each loop iteration, one boxed object at a time | the interpreter, one core |
| NumPy | each array operation calls a precompiled C loop; `@` calls BLAS | C loops on one core; BLAS on many cores |
| Numba | `@njit` compiles a Python loop to machine code (LLVM) at the first call | compiled code, one core or many with `prange` |
| JAX | array operations dispatched one by one, or traced and compiled as a whole by XLA with `jit` | XLA on CPU threads or on the GPU |

## The differences that explain the gaps

**1. Interpreter or compiled code.**
Pure Python pays for type checks and object handling at every element: 7x to 15000x slower than
the others. The three libraries all run compiled loops.

**2. One pass or several (temporary arrays).**
NumPy runs one C loop per operation and stores each intermediate result in a new array, so an
expression like `2 * x * (y - a)` reads and writes memory several times. Numba (one hand-written
loop) and JAX `jit` (fusion of operations) make a single pass. This is why they beat NumPy on sum of
squares and linear regression.

**3. Specialised library or hand-written loop.**
For the matrix product NumPy and JAX call an optimised BLAS (blocking, SIMD, many threads). A
Numba triple loop cannot compete: about 120x slower.

**4. One core or many.**
NumPy element-wise operations use one core. Numba uses many only with `parallel=True` and `prange`.
XLA and BLAS use many by default.

**5. Fixed costs: compilation and dispatch.**
Numba and JAX `jit` compile at the first call (excluded from the timings, but real). Without `jit`,
JAX pays a dispatch cost for each operation, which is why plain JAX can be slower than NumPy on many
small operations.

**6. CPU or GPU.**
JAX can run on the GPU: large element-wise work gains 40x to 160x when the data is already there,
but float64 matrix products gain little on a consumer card, and small arrays lose to launch costs.

## Summary

| | Compiled | Fuses operations | Threads | GPU | Fixed cost | Best for |
|---|---|---|---|---|---|---|
| Pure Python | no | - | 1 | no | none | prototypes, tiny data |
| NumPy | yes (in advance) | no | 1, many for BLAS | no | very low | standard array operations |
| Numba | yes (first call) | yes (your loop) | 1, or many with `prange` | limited | compilation | custom loops |
| JAX | yes (`jit`, first call) | yes, with `jit` | many | yes | compilation, dispatch | repeated array code, GPU, gradients |
