# Python performance benchmarks

Comparison of execution time for the same computation written with:

- pure Python (loops)
- NumPy (vectorised)
- Numba (`@njit`)
- JAX on CPU and GPU, with and without `jax.jit`

How each framework works and how they compare: [Docs/frameworks.md](Docs/frameworks.md).

Dependencies, on top of the root environment: `pip install -r requirements.txt` (Numba, JAX on CPU).

| Benchmark | Notebook | Results |
|---|---|---|
| Sum of squares | `sum_of_squares/benchmark_sum_of_squares.ipynb` | ![](sum_of_squares/Intel_Core_i7-13700F/sum_of_squares.png) |
| Sine of an array | `sinus/benchmark_sinus.ipynb` | ![](sinus/Intel_Core_i7-13700F/sinus.png) |
| Matrix multiplication | `matrix_multiplication/benchmark_matrix_multiplication.ipynb` | ![](matrix_multiplication/Intel_Core_i7-13700F/matrix_multiplication.png) |
| Linear regression (10^4 to 10^7 points) | `linear_regression/benchmark_reg_lin.ipynb` | ![](linear_regression/Intel_Core_i7-13700F/linear_regression_10000000.png) |

Every notebook runs with or without a GPU: the JAX GPU cases run only when JAX sees a GPU (CUDA-enabled
JAX, see the [root README](../../../README.md)). The size is set in the `Parameters` cell at the top.
Notebook outputs are not stored in git: results are saved as PNG, interactive HTML (open the `.html` files in a browser)
and JSON (the times), in a folder named after the machine: `<benchmark>/<machine>/`. The machine name is `$MACHINE`,
by default the CPU model, e.g. `Intel_Core_i7-13700F` (to choose it, set it before starting Jupyter:
`MACHINE=my-laptop jupyter lab`); the results in git are in `Intel_Core_i7-13700F/`.
PNG export uses `kaleido`, which needs Chrome: if `write_image` fails, run `plotly_get_chrome` once.

The i7-13700F results below were measured on December 17, 2026 with the merged notebooks (one notebook per
benchmark, CPU and GPU cases in the same run).

### Comparing machines

Run the notebooks on each machine (each gets its own folder), gather the `<benchmark>/<machine>/` folders in one repository, then run
`python compare_machines.py`. For each figure measured on two machines or more, it writes
`<benchmark>/<figure>_comparison.html/.png`: the median times side by side, one color per machine.

## Hardware

- CPU: Intel Core i7-13700F (16 cores / 24 threads), 32 GB RAM
- GPU: NVIDIA GeForce RTX 4070 Ti (12 GB), driver 620.85, JAX with CUDA 12 (`jax[cuda12]`)
- Versions: Python 3.11, NumPy 2.4, Numba 0.68, JAX 0.10 (`jax[cuda12]`)

Second machine (CPU-only notebooks): Intel Core Ultra 5 325 laptop (4 P-cores + 4 low-power E-cores, 8 threads),
32 GB RAM, no NVIDIA GPU; Python 3.11, NumPy 2.4, Numba 0.68, JAX 0.10 (CPU).

## Results

Median times of the repeated calls, float64 everywhere. Pure Python is timed once.

CPU cases:

| Benchmark | Python | NumPy | Numba | JAX | JAX JIT |
|---|---|---|---|---|---|
| Sum of squares, 10^7 elements | 0.40 s | 11.4 ms | 5.0 ms | 5.6 ms | 0.77 ms |
| Sine, 10^8 elements | 8.2 s | 1.13 s | 1.16 s | 0.24 s | 0.24 s |
| Matrix product, 1000 x 1000 | 67 s | 4.4 ms | 0.53 s | 3.7 ms | 3.8 ms |

GPU cases (same runs, data already on the GPU):

| Benchmark | NumPy | JAX CPU JIT | JAX GPU | JAX GPU JIT |
|---|---|---|---|---|
| Sum of squares, 10^7 elements | 11.4 ms | 0.77 ms | 0.68 ms | 0.29 ms |
| Sine, 10^8 elements | 1.13 s | 0.24 s | 7.0 ms | 6.9 ms |
| Matrix product, 1000 x 1000 | 4.4 ms | 3.8 ms | 3.6 ms | 3.7 ms |

Linear regression, gradient descent with 100 iterations (`benchmark_reg_lin.ipynb`, run with `N` = 10^4, 10^6, 10^7):

| Points | Python | NumPy | Numba | Numba parallel | JAX CPU | JAX CPU JIT | JAX GPU | JAX GPU JIT |
|---|---|---|---|---|---|---|---|---|
| 10^4 | 60 ms | 1.8 ms | 0.41 ms | 6.5 ms | 0.28 s | 0.40 ms | 0.33 s | 2.5 ms |
| 10^6 | 6.0 s | 0.28 s | 40 ms | 13 ms | 0.45 s | 43 ms | 0.35 s | 5.8 ms |
| 10^7 | 59 s | 3.5 s | 0.63 s | 0.21 s | 4.7 s | 0.79 s | 0.45 s | 38 ms |

CPU only on the second machine, Intel Core Ultra 5 325 (December 15, 2026):

| Benchmark | Python | NumPy | Numba | JAX | JAX JIT |
|---|---|---|---|---|---|
| Sum of squares, 10^7 elements | 0.46 s | 11.4 ms | 6.6 ms | 17.3 ms | 0.99 ms |
| Sine, 10^8 elements | 8.8 s | 1.78 s | 1.90 s | 0.77 s | 0.77 s |
| Matrix product, 1000 x 1000 | 84 s | 15.7 ms | 0.97 s | 14.9 ms | 15.7 ms |

Linear regression, 10^6 points: Python 11.3 s, NumPy 0.53 s, Numba 81 ms, Numba parallel 20 ms,
JAX CPU 1.18 s, JAX CPU JIT 0.10 s.

Compared with the i7-13700F ([`compare_machines.py`](compare_machines.py), median times side by side):

![](sum_of_squares/sum_of_squares_comparison.png)
![](sinus/sinus_comparison.png)
![](matrix_multiplication/matrix_multiplication_comparison.png)
![](linear_regression/linear_regression_1000000_comparison.png)

- Code that runs on one core (pure Python, NumPy element-wise, Numba) is as fast to 2x slower on
  the laptop: the speed of one core and of the memory are close on both machines.
- Code that uses every core on compute-heavy work (JAX on the sine, the BLAS matrix product of NumPy
  and JAX) is 3.2x to 4x slower: 8 threads against 24.
- JAX JIT on the sum of squares is only 1.3x slower: this reduction reads 80 MB once, its speed is set
  by the memory bandwidth, which is close on both machines (as in the C++ benchmark).
- Linear regression, 10^6 points: JAX CPU JIT takes 0.10 s on the laptop against 43 ms on the i7.
- From one run to the next on the laptop, times vary by up to 1.5x (pure Python matrix product: 57 s
  then 84 s; Numba sine: 2.2 s then 1.9 s), probably because a laptop changes its frequency with its
  temperature.

## Conclusions

- Pure Python loops are 7x (sine) to 15000x (matrix product) slower than NumPy: never loop over large arrays in Python.
- Numba is the simplest speed-up for an explicit loop: on the sum of squares it is 2.3x faster than NumPy, and 6x to 7x on the
  linear regression, because it does not allocate temporary arrays. On a simple element-wise function (sine) it is only
  as fast as NumPy.
- Do not rewrite with loops what a library already does: the naive Numba matrix product is 120x slower than `np.dot`,
  which calls an optimized BLAS.
- Numba `parallel=True` only pays off on large data: 3x faster than serial Numba at 10^6 and 10^7 points, but 16x slower
  at 10^4 points (thread start-up cost).
- JAX on CPU beats NumPy on element-wise work: 5x on the sine and 15x on the sum of squares with JIT (multithreaded,
  vectorized code; JIT also fuses `x ** 2` and the sum into one pass). For a single operation (sine) JIT changes nothing.
- JAX CPU JIT on the linear regression is as fast as serial Numba (0.40 ms at 10^4 points, 43 ms against 40 ms at
  10^6), but parallel Numba is 3x to 4x faster on large data (0.21 s against 0.79 s at 10^7).
- On the GPU, JAX is 40x (sum of squares) to 160x (sine of 10^8 elements) faster than NumPy, and 90x on the linear
  regression at 10^7 points with JIT.
- Without JIT, JAX pays a dispatch cost for every operation: the 100-iteration regression takes 0.33 to 0.45 s on GPU
  whatever the size, slower than NumPy up to 10^6 points. With `jit` + `fori_loop` the whole loop runs as one compiled kernel.
- The GPU does not help the matrix product here: in float64, the RTX 4070 Ti (a consumer GPU, FP64 at 1/64 of the FP32
  rate) is as fast as the CPU BLAS. Use float32 or a datacenter GPU for this kind of work.
- On small data (10^4 points) the GPU is slower than Numba and JAX JIT on CPU (2.5 ms against 0.40 ms): launch
  costs dominate.
- Compilation cost: the first Numba call takes 0.3 to 1.3 s, the first JAX JIT call 10 to 160 ms. It only pays off if
  the function is called many times or on large data.
- Warning: never time the **first** call of a Numba / JAX-jitted function: it includes compilation. Warm up first.

## Timing helpers

- [`benchmark_utils.py`](benchmark_utils.py): used by all notebooks. `benchmark` times the first call (includes compilation) separately from the median of repeated calls and waits for JAX results; `check_results` verifies that all implementations agree; `plot_results` saves the bar chart and the times in `<machine>/`.
- [`minimal_time_decorator.py`](minimal_time_decorator.py): `@measure_time` prints and returns the execution time of a function.
- [`profile_decorator.py`](profile_decorator.py): `@profile` / `@profile("tag")` accumulates call counts and total time per tag; `get_profiling_stats()` returns the summary.

```python
from profile_decorator import profile, get_profiling_stats

@profile
def f(x): ...

f(1); f(2)
print(get_profiling_stats())
```
