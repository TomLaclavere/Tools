# Python numerical frameworks compared

This document explains the four ways of computing used in the Python benchmarks: pure Python,
NumPy, Numba and JAX. For each one it covers what it is, how it executes code, how it is used in the
notebooks, the pitfalls met while writing the benchmarks, and what the measurements say. It ends with
a side-by-side comparison and a guide for choosing one.

The numbers come from the [README](../README.md) (median of 5 calls after a first call, float64
everywhere), measured on December 17, 2026 on an Intel Core i7-13700F (16 cores / 24 threads, 32 GB RAM)
with an NVIDIA GeForce RTX 4070 Ti, Python 3.11, NumPy 2.4, Numba 0.68, JAX 0.10.

Contents:

1. [The four benchmarks](#1-the-four-benchmarks)
2. [Vocabulary](#2-vocabulary)
3. [Pure Python](#3-pure-python)
4. [NumPy](#4-numpy)
5. [Numba](#5-numba)
6. [JAX](#6-jax)
7. [Side-by-side comparison](#7-side-by-side-comparison)
8. [Which one to choose](#8-which-one-to-choose)
9. [How to benchmark correctly](#9-how-to-benchmark-correctly)
10. [Limits of these benchmarks](#10-limits-of-these-benchmarks)

---

## 1. The four benchmarks

Each benchmark stresses something different:

| Benchmark | Computation | What it stresses |
|---|---|---|
| Sum of squares | `sum(x[i]**2)`, 10^7 elements | a reduction: one pass over memory, one result |
| Sine | `sin(x[i])`, 10^8 elements | an element-wise function, more costly than a multiplication |
| Matrix product | `A @ B`, 1000 x 1000 | compute-bound: 2 x 10^9 operations on 16 MB of data |
| Linear regression | 100 steps of gradient descent on `y = a x + b`, 10^4 to 10^7 points | a loop of small array operations, repeated |

## 2. Vocabulary

**Interpreter.** A program that executes code instruction by instruction, deciding at each step
what to do. CPython (the standard Python) is one.

**Compiler / JIT.** A compiler translates code to machine instructions before running it. A
Just-In-Time (JIT) compiler does it at run time, the first time a function is called, using the
types of the actual arguments.

**Vectorised code (NumPy sense).** Code that applies an operation to a whole array in one call
(`np.sin(x)`) instead of looping in Python. The loop still exists, but in compiled C.

**SIMD.** One processor instruction working on several values at once (4 doubles with AVX2).

**Temporary array.** An intermediate array created to hold the result of a sub-expression:
`np.sum(x**2)` first builds the whole `x**2` array, then sums it.

**Fusion.** Compiling several operations into one loop, so that intermediate values stay in
registers instead of going through memory as temporary arrays.

**Host / device.** The CPU and its RAM (host) versus the GPU and its own memory (device).

**GIL.** CPython's Global Interpreter Lock: only one thread executes Python bytecode at a time, so
Python threads do not speed up pure Python computations.

---

## 3. Pure Python

**What it is.** Python code with `for` loops over lists of floats, run by the CPython interpreter.

**How it executes.** Every operation goes through the interpreter:

- each float is a full Python object (24 bytes, with a type pointer and a reference count), stored
  anywhere in memory; a list only holds pointers to them;
- `x[i] ** 2` looks up the type of `x[i]`, finds its `__pow__` method, allocates a new float
  object for the result, and so on for each step;
- one core only, no SIMD, because of the GIL and the dynamic types.

**In the notebooks.**

```python
def sum_of_squares_python(x):
    total = 0.0
    for i in range(len(x)):
        total += x[i] ** 2
    return total
```

The inputs are converted with `x_numpy.tolist()`: a list of Python floats is faster to loop over
than a NumPy array, whose elements would be converted to Python objects one by one at each access.

**Results.** It is the slowest everywhere: 0.40 s for the sum of squares (35x NumPy), 8.2 s for the
sine of 10^8 elements (7x), 67 s for the matrix product (15000x), 59 s for the regression on 10^7
points (17x). It is timed only once (`n_repeat=0`), since it does not get faster.

**Use it for**: logic, small data, prototypes. **Never** for loops over large numerical arrays.

---

## 4. NumPy

**What it is.** The base array library of scientific Python. An `ndarray` is a contiguous block of
typed values (e.g. float64) plus its shape: no Python object per element.

**How it executes.**

- Element-wise operations ("ufuncs": `*`, `np.sin`, `np.multiply`...) are C loops, compiled with
  SIMD versions for the running CPU, **single-threaded**.
- Linear algebra (`np.dot`, `@`, `np.linalg`) calls a BLAS / LAPACK library (OpenBLAS or MKL),
  highly optimised and **multithreaded**.
- Each call is separate: an expression like `np.mean((a * x + b - y) * x)` creates a temporary
  array for each intermediate result and reads it back. Memory traffic grows with the number of
  operations.

**In the notebooks.**

```python
def sum_of_squares_numpy(x):
    return np.sum(x**2)          # temporary array x**2, then a second pass to sum it

def dot_numpy(A, B):
    return np.dot(A, B)          # BLAS

def grad_numpy(params, x, y):
    error = model(params, x) - y
    return np.array([np.mean(error * x), np.mean(error)])
```

**Results.** NumPy is the reference of every table:

- 11.4 ms for the sum of squares, 4.4 ms for the matrix product, 0.28 s for 100 regression steps
  on 10^6 points;
- the matrix product is where it shines: BLAS is cache-blocked, vectorised and multithreaded,
  120x faster than a naive compiled loop (Numba);
- its weak points are the temporaries (beaten by Numba and JAX JIT, which avoid them) and the single
  thread of the ufuncs (beaten by JAX on the sine).

**Strengths**: universal, stable, no compilation time, every other library speaks its arrays.
**Weaknesses**: temporaries, one thread for element-wise work, CPU only, and an algorithm that does
not fit array operations (a loop with dependencies between iterations) cannot be written efficiently.

---

## 5. Numba

**What it is.** A JIT compiler for a subset of Python and NumPy, built on LLVM (the compiler
infrastructure behind Clang). You write ordinary loops; Numba compiles them to machine code.

**How it executes.**

- `@njit` ("no Python" mode): at the first call, Numba infers the type of every variable from the
  argument types, compiles the function, and caches the machine code for this signature. Later calls
  with the same types go straight to the machine code. A call with new types triggers a new
  compilation.
- The compiled loop works on raw memory, without Python objects, and LLVM vectorises it when it can.
- `@njit(parallel=True)` with `prange` instead of `range` splits the loop over threads; reductions
  like `total += ...` are handled automatically.
- `fastmath=True` allows the compiler to reorder floating-point operations (e.g. to vectorise a sum),
  at the cost of tiny rounding differences.

**In the notebooks.**

```python
@njit
def sum_of_squares_numba(x):
    total = 0.0
    for i in range(len(x)):
        total += x[i] ** 2       # no temporary array: one pass, one register
    return total

@njit(parallel=True, fastmath=True)
def grad_numba_opt(params, x, y):
    grad0, grad1 = 0.0, 0.0
    n = x.shape[0]
    for i in prange(n):          # split over threads, reductions handled by Numba
        error = model_numba(params, x[i]) - y[i]
        grad0 += error * x[i]
        grad1 += error
    return grad0 / n, grad1 / n
```

**Pitfalls met.**

- The first call includes compilation (0.3 to 1.3 s here): never time it as if it were the run time.
- Passing Python lists instead of NumPy arrays makes Numba convert ("reflect") them at each call:
  slow, and deprecated. Pass arrays.
- Every function called from a `@njit` function must itself be compiled by Numba (`model_numba`):
  a plain Python function cannot be called from compiled code.
- Only a subset of Python and NumPy is supported: no arbitrary objects, limited strings and dicts.

**Results.**

| | NumPy | Numba | Numba `parallel=True` |
|---|---|---|---|
| Sum of squares, 10^7 | 11.4 ms | 5.0 ms | - |
| Sine, 10^8 | 1.13 s | 1.16 s | - |
| Matrix product, 1000 x 1000 | 4.4 ms | 0.53 s | - |
| Regression, 10^4 points | 1.8 ms | 0.41 ms | 6.5 ms |
| Regression, 10^6 points | 0.28 s | 40 ms | 13 ms |
| Regression, 10^7 points | 3.5 s | 0.63 s | 0.21 s |

- Faster than NumPy when NumPy needs temporaries: 2.3x on the sum of squares, 6x to 7x on the regression
  (the gradient is computed in a single pass, without the arrays `error` and `error * x`).
- Equal to NumPy on a single element-wise function (sine): both are one compiled loop.
- 120x slower than NumPy on the matrix product: a naive triple loop cannot compete with BLAS (cache
  blocking, multithreading). Do not rewrite what a library already does well.
- `parallel=True` pays off only on large data: 3x faster at 10^6 and 10^7 points, but 16x slower at
  10^4 points, where starting the threads costs more than the work.

**Strengths**: loops become fast with a decorator; ideal for algorithms that are naturally written as
loops (dependencies between iterations, conditions inside the loop). **Weaknesses**: compilation
time, a restricted subset of Python, CPU only in practice (its CUDA support is limited).

---

## 6. JAX

**What it is.** A library from Google with a NumPy-like API (`jax.numpy`) and composable
transformations of functions: `jit` (compilation), `grad` (automatic differentiation), `vmap`
(automatic batching). It compiles through XLA, the compiler used by TensorFlow, for CPU, GPU and TPU.

**How it executes.**

- **Without `jit`**: each `jnp` operation is sent to XLA separately and runs as its own compiled
  kernel ("op-by-op"). This costs a dispatch overhead per operation.
- **With `@jax.jit`**: at the first call, JAX *traces* the function: it runs it with abstract
  values to record the sequence of operations, then XLA compiles the whole sequence at once and
  fuses operations into a few kernels. Later calls with the same shapes and types reuse it.
- **Asynchronous dispatch**: a JAX call returns as soon as the work is queued, before it is
  computed. `jax.block_until_ready(result)` waits for it.
- **Devices**: an array lives on a device (`jax.device_put(x, gpu_device)`); computations run where
  their inputs are.
- **Functional style**: arrays are immutable; a function must not have side effects to be jitted.

**In the notebooks.**

```python
jax.config.update("jax_enable_x64", True)   # JAX uses float32 by default

@jaxjit
def sum_of_squares_jax_jit(x):
    return jnp.sum(x**2)                      # x**2 and the sum fused: no temporary array

def chi2(params, x, y):
    return 0.5 * jnp.mean((model(params, x) - y) ** 2)

grad_chi2 = jax.grad(chi2)                    # gradient computed automatically

@jaxjit
def train_jax_jit(params, x, y, learning_rate, iterations):
    def step(_, p):
        return p - learning_rate * grad_chi2(p, x, y)
    return jax.lax.fori_loop(0, iterations, step, params)   # the whole loop compiled once
```

**Pitfalls met.**

- **Async dispatch**: timing a JAX call without `block_until_ready` measures only the time to queue
  it. `benchmark_utils.benchmark` always waits for the result.
- **float32 by default**: without `jax_enable_x64`, JAX computes in single precision and does half
  the work of NumPy: the comparison is unfair.
- **Python loops inside `jit`** are unrolled during tracing: 100 iterations become 100 copies of the
  body, slow to compile. `jax.lax.fori_loop` compiles the loop body once.
- **Device placement**: a function runs on the device of its inputs. The CPU and GPU versions differ
  only by the `device_put` of their data.
- **Recompilation**: a new input shape or dtype triggers a new trace and compilation.
- Automatic differentiation gives the exact gradient of the function written: the factor 0.5 in
  `chi2` makes it match the hand-written gradient of the other versions.

**Results on CPU.**

| | NumPy | JAX | JAX JIT |
|---|---|---|---|
| Sum of squares, 10^7 | 11.4 ms | 5.6 ms | 0.77 ms |
| Sine, 10^8 | 1.13 s | 0.24 s | 0.24 s |
| Matrix product, 1000 x 1000 | 4.4 ms | 3.7 ms | 3.8 ms |
| Regression, 10^4 points | 1.8 ms | 0.28 s | 0.40 ms |
| Regression, 10^6 points | 0.28 s | 0.45 s | 43 ms |
| Regression, 10^7 points | 3.5 s | 4.7 s | 0.79 s |

- Faster than NumPy on element-wise work: XLA's CPU code is vectorised and multithreaded, NumPy's
  ufuncs are single-threaded (5x on the sine).
- `jit` helps when there are several operations to fuse (15x NumPy on the sum of squares, against 2x
  without `jit`), and changes nothing for a single operation (sine, matrix product).
- On the regression, `jit` + `fori_loop` turns 100 steps of ~10 dispatched operations into one
  compiled program: 4x to 7x faster than NumPy, as fast as serial Numba up to 10^6 points, but 4x
  slower than parallel Numba at 10^7 points. Without `jit`, JAX is slower than NumPy at every size.

**Results on GPU.**

| | NumPy | JAX GPU | JAX GPU JIT |
|---|---|---|---|
| Sum of squares, 10^7 | 11.4 ms | 0.68 ms | 0.29 ms |
| Sine, 10^8 | 1.13 s | 7.0 ms | 6.9 ms |
| Matrix product, 1000 x 1000 | 4.4 ms | 3.6 ms | 3.7 ms |
| Regression, 10^4 points | 1.8 ms | 0.33 s | 2.5 ms |
| Regression, 10^6 points | 0.28 s | 0.35 s | 5.8 ms |
| Regression, 10^7 points | 3.5 s | 0.45 s | 38 ms |

- Element-wise work: 40x (sum of squares) to 160x (sine) faster than NumPy, with data already on the
  GPU.
- Matrix product: no gain. In float64 the RTX 4070 Ti (a consumer GPU) computes at 1/64 of its
  float32 rate, about as fast as the CPU's BLAS. Use float32, or a datacenter GPU, for this kind of
  work.
- Regression without `jit`: 0.33 to 0.45 s whatever the size, because each of the ~10 operations of
  each of the 100 steps pays a dispatch cost. Slower than NumPy up to 10^6 points.
- Regression with `jit` + `fori_loop`: the 100 steps run as one compiled program, 90x faster than
  NumPy at 10^7 points.
- Small data (10^4 points): the GPU is slower than Numba and JAX JIT on the CPU (2.5 ms against
  0.40 ms), launch costs dominate.

**Strengths**: NumPy-like code, the same code on CPU, GPU and TPU, automatic differentiation, fusion
by `jit`. **Weaknesses**: compilation time (10 to 160 ms here), functional style (no in-place
updates, no side effects), recompilation on new shapes, float32 by default, asynchronous calls to
keep in mind.

---

## 7. Side-by-side comparison

**Design.**

| | Pure Python | NumPy | Numba | JAX |
|---|---|---|---|---|
| Kind | interpreter | compiled C library | JIT compiler (LLVM) | library + compiler (XLA) |
| You write | loops | array operations | loops | array operations |
| Compilation | none | ahead of time (in the library) | first call, per type signature | first call, per shape and dtype (`jit`) |
| Threads | 1 (GIL) | 1 for ufuncs, many for BLAS | 1, or many with `prange` | many (XLA) |
| Fusion of operations | - | no (temporary arrays) | yes (one loop) | yes, with `jit` |
| GPU | no | no | limited | yes (and TPU) |
| Automatic gradient | no | no | no | yes (`grad`) |

**Speed-up against NumPy** (CPU unless stated; above 1 = faster than NumPy).

| | Python | Numba | Numba parallel | JAX | JAX JIT | JAX GPU JIT |
|---|---|---|---|---|---|---|
| Sum of squares, 10^7 | 0.03 | 2.3 | - | 2.0 | 15 | 40 |
| Sine, 10^8 | 0.14 | 1.0 | - | 4.7 | 4.7 | 160 |
| Matrix product, 1000 x 1000 | 0.00007 | 0.008 | - | 1.2 | 1.2 | 1.2 |
| Regression, 10^7 points | 0.06 | 5.6 | 17 | 0.7 | 4.4 | 92 |

What the table says:

1. **Leave the interpreter.** Any of the three libraries is 7x to 15000x faster than Python loops.
2. **Avoid temporaries when there are several operations.** Numba (one loop) and JAX `jit`
   (fusion) beat NumPy exactly where NumPy chains operations.
3. **Use the specialised library for standard operations.** BLAS (NumPy, JAX) is 120x faster than a
   hand-written compiled loop for the matrix product.
4. **The GPU wins on large element-wise work with data already on it**, not on float64 matrix
   products on a consumer card, and not on small data.
5. **Compilation and launch costs need large or repeated work** to pay off.

---

## 8. Which one to choose

| Situation | Good fit | Why |
|---|---|---|
| The computation is a few array operations, data fits in RAM | NumPy | simplest, no compilation |
| Linear algebra (products, solvers, decompositions) | NumPy (BLAS / LAPACK) | optimised libraries |
| An algorithm naturally written as a loop (dependencies, conditions) | Numba | compiled loops, minimal changes |
| A chain of array operations called many times | JAX with `jit` (or Numba) | fusion, no temporaries |
| Large element-wise work, a GPU available | JAX on GPU | 40x to 160x here |
| Optimisation, fitting, machine learning: you need gradients | JAX | `grad` |
| Small data (here 10^4 points) | NumPy or Numba, single-threaded | thread and GPU overheads dominate |
| Logic, glue code, small lists | pure Python | readability |

---

## 9. How to benchmark correctly

The first versions of these notebooks gave misleading results. The fixes are now in
[`benchmark_utils.py`](../benchmark_utils.py) and are good rules in general:

- **Time the first call separately.** It includes Numba and JAX compilation. `benchmark` reports
  the first call and the median of the following calls.
- **Use the median of several calls**, not a single one: it is robust to system noise.
- **Wait for asynchronous results** (`jax.block_until_ready`), or JAX looks instantaneous.
- **Compare the same work**: same precision (float64 everywhere, `jax_enable_x64`), same inputs, no
  function modifying its inputs in place (the next call would get different data).
- **Check the results**: `check_results` verifies that every implementation agrees with NumPy. A
  fast wrong answer is worthless.
- **Give each library its natural input**: lists for pure Python, NumPy arrays for Numba, arrays on
  the right device for JAX.

---

## 10. Limits of these benchmarks

- **Small functions.** Real programs mix computation, I/O and Python logic; speed-ups on a whole
  program are smaller than on an isolated kernel.
- **GPU data already on the device.** Transfers from host to GPU are not timed here (the data is
  moved with `device_put` before). The C++ benchmark uses the opposite convention for its `cuda` and
  `sycl` versions (transfers included at every call), and the same as here for `cuda_resident` and
  `sycl_resident`: compare JAX on GPU with the resident versions only. See
  [`../../Benchmark_Cpp/Docs/frameworks.md`](../../Benchmark_Cpp/Docs/frameworks.md).
- **Default settings.** Thread counts, BLAS library, XLA flags and Numba options were not tuned.
- **One machine, one GPU.** A datacenter GPU (good float64) or another CPU would change the matrix
  product results the most.
